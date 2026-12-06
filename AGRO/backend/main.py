from fastapi import FastAPI, Depends, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from sqlalchemy import func
import models, schemas, database
import os
import json
import time
import random
import uuid
import shutil
from typing import List, Optional
from math import ceil

from ml_inference import MODEL_DISPLAY_NAMES, classifier_instance

app = FastAPI(
    title="PapayaVision AI API — Papaya Image Classifier",
    description="Papaya image classification with EfficientNetV2-B2, MobileNetV2, and baseline CNN models.",
    version="2.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Database
database.init_db()

# Ensure uploads directory exists
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Mount static files for uploads
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

# Mount sample test images
SAMPLES_DIR = "sample_test_images"
os.makedirs(SAMPLES_DIR, exist_ok=True)
app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")

# Mount metric graphs directory for PNG charts
GRAPHS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metric_graphs")
os.makedirs(GRAPHS_DIR, exist_ok=True)
app.mount("/metric_graphs", StaticFiles(directory=GRAPHS_DIR), name="metric_graphs")

@app.get("/api/metric-graphs")
def list_metric_graphs():
    graphs = []
    model_labels = {
        "efficientnetv2_b2": "EfficientNetV2-B2",
        "mobilenet_v2": "MobileNetV2",
        "baseline_cnn": "Baseline CNN",
    }
    metadata = {}
    for model_id, model_name in model_labels.items():
        prefix = model_id
        metadata.update({
            f"{prefix}_metrics.png": {"title": f"{model_name} Evaluation Dashboard", "category": "Model Metrics", "desc": "Training curves, labeled class scores, held-out confusion matrix, and deployment metrics"},
            f"{prefix}_loss_curve.png": {"title": f"{model_name} Training and Validation Loss", "category": "Model Metrics", "desc": "Epoch-wise loss with values labeled on the graph"},
            f"{prefix}_accuracy_curve.png": {"title": f"{model_name} Training and Validation Accuracy", "category": "Model Metrics", "desc": "Epoch-wise accuracy with values labeled on the graph"},
            f"{prefix}_per_class_metrics.png": {"title": f"{model_name} Per-Class Precision, Recall, and F1", "category": "Model Metrics", "desc": "Labeled precision, recall, and F1 scores for each class"},
            f"{prefix}_confusion_matrix.png": {"title": f"{model_name} Confusion Matrix", "category": "Model Metrics", "desc": "Held-out predictions with counts and a labeled color scale"},
            f"{prefix}_overall_scores.png": {"title": f"{model_name} Held-Out Scores", "category": "Model Metrics", "desc": "Accuracy, macro F1, and weighted F1 scores labeled on the graph"},
            f"{prefix}_inference_benchmarks.png": {"title": f"{model_name} Inference Benchmarks", "category": "Model Metrics", "desc": "Labeled inference latency, parameter count, and checkpoint size"},
        })
    metadata.update({
        "model_comparison_scores.png": {"title": "Model Comparison Scores", "category": "Model Metrics", "desc": "Side-by-side held-out accuracy and F1 scores with measured values"},
        "model_comparison_accuracy_loss.png": {"title": "Model Accuracy and Loss Comparison", "category": "Model Metrics", "desc": "Held-out validation accuracy and loss by epoch for all three models; final values are labeled"},
        "model_comparison_deployment_metrics.png": {"title": "Model Deployment Benchmarks", "category": "Model Metrics", "desc": "Side-by-side inference latency, parameter count, and checkpoint size with values"},
        "dataset_statistics.png": {"title": "Dataset Statistics", "category": "Dataset", "desc": "Class counts, stratified training and validation split, and duplicate-removal summary"},
        "five_fold_cv_performance.png": {"title": "Five-Fold Cross-Validation Performance", "category": "Evaluation Tables", "desc": "Mean and standard deviation of accuracy, precision, recall, and F1 across five stratified folds"},
        "five_fold_all_models_comparison.png": {"title": "Five-Fold Comparison: All Models", "category": "Evaluation Tables", "desc": "Fold mean and sample standard deviation for Baseline CNN, EfficientNetV2-B2, and MobileNetV2"},
        "five_fold_all_models_fold_scores.png": {"title": "Five-Fold Metrics by Model and Fold", "category": "Evaluation Tables", "desc": "Fold-level accuracy, precision, recall, and F1 scores for all three models"},
        "five_fold_oof_bootstrap_ci.png": {"title": "Five-Fold Out-of-Fold Confidence Intervals", "category": "Evaluation Tables", "desc": "Out-of-fold accuracy, macro/weighted precision, recall, and F1 scores with 95% bootstrap confidence intervals"},
        "five_fold_oof_per_class_metrics.png": {"title": "Five-Fold Out-of-Fold Per-Class Metrics", "category": "Evaluation Tables", "desc": "Pooled five-fold precision, recall, F1-score, and support by class"},
        "five_fold_oof_confusion_matrix.png": {"title": "Five-Fold Out-of-Fold Confusion Matrices", "category": "Evaluation Tables", "desc": "Pooled five-fold counts for each true and predicted class by model"},
        "five_fold_cv_mean_std_metrics.png": {"title": "Five-Fold Metric Means and Variability", "category": "Five-Fold Analysis", "desc": "Fold mean and sample standard deviation for all seven metrics across all models"},
        "five_fold_cv_all_metrics_by_fold.png": {"title": "All Metrics by Fold", "category": "Five-Fold Analysis", "desc": "Accuracy, macro and weighted precision, recall, and F1 across the five validation folds"},
        "five_fold_oof_all_metrics_comparison.png": {"title": "Pooled OOF Metrics Comparison", "category": "Five-Fold Analysis", "desc": "All seven pooled out-of-fold metrics compared across the three models"},
        "five_fold_oof_per_class_comparison.png": {"title": "Pooled Per-Class Metrics Comparison", "category": "Five-Fold Analysis", "desc": "Per-class precision, recall, and F1 compared across the three models"},
        "five_fold_oof_confusion_heatmaps.png": {"title": "Pooled Confusion Matrix Heatmaps", "category": "Five-Fold Analysis", "desc": "Pooled out-of-fold confusion matrices with counts and within-class percentages"},
        "five_fold_oof_overall_confidence_intervals.png": {"title": "Overall OOF Bootstrap Intervals", "category": "Five-Fold Analysis", "desc": "Pooled out-of-fold metric scores and 95% bootstrap confidence intervals"},
        "five_fold_oof_per_class_confidence_intervals.png": {"title": "Per-Class OOF Bootstrap Intervals", "category": "Five-Fold Analysis", "desc": "Per-class pooled out-of-fold scores and 95% bootstrap confidence intervals"},
        "five_fold_comparative_model_performance.png": {"title": "Comparative Five-Fold Model Performance", "category": "Five-Fold Analysis", "desc": "Fold mean and sample SD for all seven metrics across the three models"},
        "five_fold_validation_accuracy_comparison.png": {"title": "Comparative Five-Fold Validation Accuracy", "category": "Five-Fold Analysis", "desc": "Accuracy mean and sample SD compared across the three models"},
        "five_fold_baseline_cnn_diagnostic_dashboard.png": {"title": "Baseline CNN Five-Fold Diagnostic Dashboard", "category": "Five-Fold Analysis", "desc": "Fold scores, pooled confusion matrix, per-class metrics, and fold variability"},
        "five_fold_efficientnetv2_b2_diagnostic_dashboard.png": {"title": "EfficientNetV2-B2 Five-Fold Diagnostic Dashboard", "category": "Five-Fold Analysis", "desc": "Fold scores, pooled confusion matrix, per-class metrics, and fold variability"},
        "five_fold_mobilenet_v2_diagnostic_dashboard.png": {"title": "MobileNetV2 Five-Fold Diagnostic Dashboard", "category": "Five-Fold Analysis", "desc": "Fold scores, pooled confusion matrix, per-class metrics, and fold variability"},
        "five_fold_confusion_matrix_baseline_cnn.png": {"title": "Baseline CNN Five-Fold Confusion Matrix", "category": "Five-Fold Analysis", "desc": "Pooled out-of-fold Baseline CNN confusion matrix with counts and within-class percentages"},
        "five_fold_confusion_matrix_efficientnetv2_b2.png": {"title": "EfficientNetV2-B2 Five-Fold Confusion Matrix", "category": "Five-Fold Analysis", "desc": "Pooled out-of-fold EfficientNetV2-B2 confusion matrix with counts and within-class percentages"},
        "five_fold_confusion_matrix_mobilenet_v2.png": {"title": "MobileNetV2 Five-Fold Confusion Matrix", "category": "Five-Fold Analysis", "desc": "Pooled out-of-fold MobileNetV2 confusion matrix with counts and within-class percentages"},
        "five_fold_validation_f1_bootstrap_ci.png": {"title": "Five-Fold Validation F1 Confidence Intervals", "category": "Five-Fold Analysis", "desc": "Pooled OOF macro F1 and 95% bootstrap confidence intervals"},
        "five_fold_per_class_f1_bootstrap_ci.png": {"title": "Five-Fold Per-Class F1 Confidence Intervals", "category": "Five-Fold Analysis", "desc": "Pooled OOF per-class F1 and 95% bootstrap confidence intervals"},
        "five_fold_accuracy_by_fold.png": {"title": "Five-Fold Validation Accuracy by Fold", "category": "Five-Fold Analysis", "desc": "Labeled fold-by-fold accuracy for all three models; legend shows mean and sample SD"},
        "five_fold_dataset_statistics.png": {"title": "Five-Fold Dataset Statistics", "category": "Five-Fold Analysis", "desc": "Class counts and proportions with duplicate-removal details from the five-fold dataset"},
        "model_performance_table.png": {"title": "Model Performance Table", "category": "Evaluation Tables", "desc": "Held-out accuracy, F1, latency, parameters, and checkpoint size"},
        "model_per_class_metrics_table.png": {"title": "Per-Class Metrics Table", "category": "Evaluation Tables", "desc": "Held-out precision, recall, F1-score, and support by model and class"},
        "model_confusion_matrix_table.png": {"title": "Confusion Matrix Table", "category": "Evaluation Tables", "desc": "Counts for each true and predicted class by model"},
        "model_confidence_intervals.png": {"title": "Held-Out Confidence Intervals", "category": "Evaluation Tables", "desc": "95% Wilson accuracy and bootstrap F1 intervals for both models"},
        "model_per_class_f1_confidence_intervals.png": {"title": "Per-Class F1 Confidence Intervals", "category": "Evaluation Tables", "desc": "95% bootstrap confidence intervals for per-class F1 by model"},
    })
    for fname, meta in sorted(metadata.items()):
        graph_path = os.path.join(GRAPHS_DIR, fname)
        if os.path.isfile(graph_path):
            graphs.append({
                "filename": fname,
                "title": meta["title"],
                "category": meta["category"],
                "description": meta["desc"],
                "url": f"/metric_graphs/{fname}",
                "size_kb": round(os.path.getsize(graph_path) / 1024, 1)
            })
    return graphs

@app.get("/api/samples")
def get_sample_images():
    samples = []
    if os.path.exists(SAMPLES_DIR):
        for fname in sorted(os.listdir(SAMPLES_DIR)):
            if fname.endswith((".jpg", ".jpeg", ".png")):
                lowered_name = fname.lower()
                label = "Unripen" if "unripen" in lowered_name or "fresh" in lowered_name else (
                    "Ripen" if "ripen" in lowered_name or "semi-ripe" in lowered_name else "Defective"
                )
                samples.append({
                    "filename": fname,
                    "label": label,
                    "url": f"/samples/{fname}"
                })
    return samples


# Mock AI Logic
def mock_classification():
    classes = [schemas.PredictedClass.RIPEN, schemas.PredictedClass.UNRIPEN, schemas.PredictedClass.DEFECTIVE]
    weights = [0.4, 0.4, 0.2]
    predicted = random.choices(classes, weights=weights)[0]
    
    if predicted == schemas.PredictedClass.RIPEN:
        confidence = random.uniform(0.60, 0.95)
    elif predicted == schemas.PredictedClass.UNRIPEN:
        confidence = random.uniform(0.50, 0.85)
    else:
        confidence = random.uniform(0.40, 0.90)

    # Handcrafted feature mock scores
    texture_score = random.uniform(0.3, 0.9)
    color_score = random.uniform(0.4, 0.95)
    shape_score = random.uniform(0.5, 0.9)
    
    # Simulated processing delay (1-2 seconds)
    delay = random.uniform(1.0, 2.0)
    time.sleep(delay)
    
    return {
        "predicted_class": predicted,
        "confidence_score": confidence,
        "texture_score": texture_score,
        "color_score": color_score,
        "shape_score": shape_score,
        "processing_time_ms": int(delay * 1000)
    }

@app.get("/api/models")
def get_models_comparison():
    comparison_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models_comparison.json")
    if os.path.exists(comparison_file):
        with open(comparison_file, "r") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Model evaluation metrics have not been generated yet")

@app.get("/api/five-fold-evaluation")
def get_five_fold_evaluation():
    evaluation_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "five_fold_cv_results.json")
    if not os.path.isfile(evaluation_file):
        return JSONResponse(
            status_code=202,
            content={"status": "in_progress", "detail": "Fresh five-fold evaluation results are not available yet"},
        )
    with open(evaluation_file, "r", encoding="utf-8") as source:
        return json.load(source)

@app.get("/api/five-fold-comparison")
def get_five_fold_comparison():
    comparison_file = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "five_fold_all_models_comparison.json",
    )
    if not os.path.isfile(comparison_file):
        return JSONResponse(
            status_code=202,
            content={"status": "in_progress", "detail": "All-model five-fold comparison is not available yet"},
        )
    with open(comparison_file, "r", encoding="utf-8") as source:
        return json.load(source)

@app.post("/api/compare")
def compare_models(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    file_extension = os.path.splitext(file.filename)[1]
    unique_filename = f"compare_{uuid.uuid4()}{file_extension}"
    file_path = os.path.join(UPLOAD_DIR, unique_filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        comparison_result = classifier_instance.compare_predict(file_path)
        if "error" in comparison_result:
            if os.path.exists(file_path):
                os.remove(file_path)
            raise HTTPException(status_code=400, detail=comparison_result["error"])

        comparison_result["image_url"] = f"/uploads/{unique_filename}"
        comparison_result["image_filename"] = file.filename
        return comparison_result
    except HTTPException:
        raise
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@app.post("/api/upload", response_model=schemas.Classification)
def upload_image(
    file: UploadFile = File(...),
    model_name: Optional[str] = None,
    db: Session = Depends(database.get_db)
):
    if model_name not in (None, "efficientnetv2_b2", "mobilenet_v2", "baseline_cnn"):
        raise HTTPException(
            status_code=400,
            detail="Choose efficientnetv2_b2, mobilenet_v2, or baseline_cnn.",
        )
    content_type = file.content_type or ""
    ext = os.path.splitext(file.filename or "")[1].lower()
    if not (content_type.startswith("image/") or ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    file_extension = os.path.splitext(file.filename)[1]
    unique_filename = f"{uuid.uuid4()}{file_extension}"
    file_path = os.path.join(UPLOAD_DIR, unique_filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    start_time = time.time()
    ai_result = classifier_instance.predict(file_path, model_name=model_name)
    end_time = time.time()
    processing_time_ms = int((end_time - start_time) * 1000)

    obj_name = str(ai_result.get("Object", ""))
    if "invalid" in obj_name.lower() or not obj_name:
        # Remove the downloaded invalid image
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail="Invalid input: Not a valid papaya image")
        
    features = ai_result.get("Handcrafted Features", {})
    fallback_model_name = MODEL_DISPLAY_NAMES[classifier_instance.best_model_key]
    saved_model_name = ai_result.get("Model") or fallback_model_name

    db_classification = models.Classification(
        image_filename=file.filename,
        image_url=f"/uploads/{unique_filename}",
        predicted_class=ai_result.get("Class"),
        confidence_score=ai_result.get("Confidence", 0.0),
        color_score=features.get("Color Score", 0.0),
        texture_score=features.get("Texture Score", 0.0),
        shape_score=features.get("Shape Score", 0.0),
        processing_time_ms=processing_time_ms,
        model_name=saved_model_name
    )
    
    db.add(db_classification)
    db.commit()
    db.refresh(db_classification)
    
    return db_classification

@app.get("/api/results", response_model=schemas.PaginatedClassifications)
def get_results(
    page: int = 1, 
    limit: int = 10, 
    filter_class: str = "All", 
    db: Session = Depends(database.get_db)
):
    query = db.query(models.Classification)
    
    if filter_class in [c.value for c in schemas.PredictedClass]:
        legacy_values = {
            "Ripen": ["Ripen", "Semi-Ripe"],
            "Unripen": ["Unripen", "Fresh"],
            "Defective": ["Defective"],
        }
        query = query.filter(
            models.Classification.predicted_class.in_(legacy_values[filter_class])
        )
        
    total_count = query.count()
    total_pages = ceil(total_count / limit) if total_count > 0 else 1
    
    results = query.order_by(models.Classification.created_at.desc()).offset((page - 1) * limit).limit(limit).all()
    
    return {
        "data": results,
        "pagination": {
            "total_items": total_count,
            "total_pages": total_pages,
            "current_page": page,
            "items_per_page": limit
        }
    }

@app.get("/api/results/{id}", response_model=schemas.Classification)
def get_result(id: str, db: Session = Depends(database.get_db)):
    result = db.query(models.Classification).filter(models.Classification.id == id).first()
    if not result:
        raise HTTPException(status_code=404, detail="Result not found")
    return result

@app.delete("/api/results/{id}")
def delete_result(id: str, db: Session = Depends(database.get_db)):
    result = db.query(models.Classification).filter(models.Classification.id == id).first()
    if not result:
        raise HTTPException(status_code=404, detail="Result not found")
        
    # Delete file
    file_path = os.path.join(os.getcwd(), result.image_url.lstrip('/'))
    if os.path.exists(file_path):
        os.remove(file_path)
        
    db.delete(result)
    db.commit()
    return {"message": "Deleted successfully"}

@app.get("/api/stats", response_model=schemas.Stats)
def get_stats(db: Session = Depends(database.get_db)):
    total = db.query(models.Classification).count()
    if total == 0:
        return schemas.Stats(
            total=0, ripen=0, unripen=0, defective=0,
            ripen_percent=0.0, unripen_percent=0.0, defective_percent=0.0
        )
        
    ripen_count = db.query(models.Classification).filter(
        models.Classification.predicted_class.in_([schemas.PredictedClass.RIPEN, "Semi-Ripe"])
    ).count()
    unripen_count = db.query(models.Classification).filter(
        models.Classification.predicted_class.in_([schemas.PredictedClass.UNRIPEN, "Fresh"])
    ).count()
    defective_count = db.query(models.Classification).filter(models.Classification.predicted_class == schemas.PredictedClass.DEFECTIVE).count()
    
    return schemas.Stats(
        total=total,
        ripen=ripen_count,
        unripen=unripen_count,
        defective=defective_count,
        ripen_percent=round((ripen_count / total) * 100, 1),
        unripen_percent=round((unripen_count / total) * 100, 1),
        defective_percent=round((defective_count / total) * 100, 1)
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
