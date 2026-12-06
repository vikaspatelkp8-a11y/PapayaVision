import database, models, schemas
from datetime import datetime, timedelta
import random
import uuid
from sqlalchemy.orm import Session
import os
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
SAMPLES_DIR = os.path.join(BASE_DIR, "sample_test_images")
os.makedirs(UPLOAD_DIR, exist_ok=True)

def copy_sample_image(predicted_class, filename):
    target_path = os.path.join(UPLOAD_DIR, filename)
    source_prefix = f"sample_{predicted_class.lower()}"
    available = [f for f in os.listdir(SAMPLES_DIR) if f.startswith(source_prefix)] if os.path.exists(SAMPLES_DIR) else []
    if available:
        chosen = os.path.join(SAMPLES_DIR, random.choice(available))
        shutil.copyfile(chosen, target_path)
    else:
        with open(target_path, 'wb') as f:
            f.write(b"")
    return f"/uploads/{filename}"

def seed_database(db: Session, num_records=24):
    print(f"Seeding {num_records} realistic harvest inspection records...")
    
    classes = [schemas.PredictedClass.RIPEN, schemas.PredictedClass.UNRIPEN, schemas.PredictedClass.DEFECTIVE]
    weights = [0.50, 0.30, 0.20] # Realistic harvest distribution
    
    now = datetime.utcnow()
    
    for i in range(num_records):
        predicted = random.choices(classes, weights=weights)[0]
        
        if predicted == schemas.PredictedClass.RIPEN:
            confidence = random.uniform(0.92, 0.99)
            texture = random.uniform(0.80, 0.96)
            color = random.uniform(0.85, 0.98)
            shape = random.uniform(0.82, 0.96)
            notes = "Ripen papaya detected."
        elif predicted == schemas.PredictedClass.UNRIPEN:
            confidence = random.uniform(0.88, 0.97)
            texture = random.uniform(0.65, 0.82)
            color = random.uniform(0.68, 0.84)
            shape = random.uniform(0.70, 0.88)
            notes = "Unripen papaya detected."
        else:
            confidence = random.uniform(0.91, 0.99)
            texture = random.uniform(0.25, 0.50)
            color = random.uniform(0.20, 0.45)
            shape = random.uniform(0.30, 0.60)
            notes = "Defective papaya detected."
            
        processing_time = int(random.uniform(90, 220))
        
        # Random dates spread over last 14 days
        days_ago = random.randint(0, 14)
        hours_ago = random.randint(0, 23)
        created_at = now - timedelta(days=days_ago, hours=hours_ago)
        
        unique_filename = f"{uuid.uuid4()}.jpg"
        image_url = copy_sample_image(predicted.value, unique_filename)
        
        db_class = models.Classification(
            image_filename=f"harvest_{predicted.value.lower()}_{i+1:02d}.jpg",
            image_url=image_url,
            predicted_class=predicted,
            confidence_score=round(confidence, 3),
            texture_score=round(texture, 2),
            color_score=round(color, 2),
            shape_score=round(shape, 2),
            processing_time_ms=processing_time,
            created_at=created_at,
            notes=notes
        )
        db.add(db_class)
        
    db.commit()
    print("Database successfully seeded with realistic visual harvest records!")

if __name__ == "__main__":
    database.init_db()
    db = database.SessionLocal()
    try:
        # Clear old biased records
        db.query(models.Classification).delete()
        db.commit()
        seed_database(db, 20)
    finally:
        db.close()
