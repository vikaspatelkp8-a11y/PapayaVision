import { useState, useRef, useEffect, useCallback } from 'react';
import { useSearchParams } from 'react-router-dom';
import { 
  UploadCloud, Image as ImageIcon, Zap, CheckCircle2, AlertCircle, 
  Clock, Loader2, Activity, Sparkles, AlertTriangle, 
  Info, RefreshCw, BarChart2, Camera, Video, VideoOff, 
  SwitchCamera, Radio, Eye
} from 'lucide-react';
import api, { ServerUrl } from '../api';
import clsx from 'clsx';

export default function Classify() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialMode = searchParams.get('mode') === 'camera' ? 'camera' : 'upload';

  // Input mode: 'upload' or 'camera'
  const [sourceMode, setSourceMode] = useState(initialMode);

  // File & Analysis State
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [sampleLoading, setSampleLoading] = useState(null);
  const fileInputRef = useRef(null);

  // Camera State
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [cameraStarting, setCameraStarting] = useState(false);
  const [cameraError, setCameraError] = useState(null);
  const [facingMode, setFacingMode] = useState('environment'); // 'environment' (back) or 'user' (front)
  const [autoScan, setAutoScan] = useState(false);
  const [lastCapturedThumb, setLastCapturedThumb] = useState(null);
  const [captureFlash, setCaptureFlash] = useState(false);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);

  // Stop camera tracks cleanly
  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsCameraActive(false);
    setCameraStarting(false);
    setAutoScan(false);
  }, []);

  // Start camera stream
  const startCamera = useCallback(async (facing = facingMode) => {
    setCameraError(null);
    setCameraStarting(true);

    // Stop existing tracks first
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }

    try {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: facing },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        });
      } catch (e1) {
        console.warn('Ideal camera constraints failed, falling back to basic video:', e1);
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }

      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setIsCameraActive(true);
    } catch (err) {
      console.error('Camera access error:', err);
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        setCameraError('Camera permission was denied. Please allow camera permissions in your browser URL bar.');
      } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
        setCameraError('No camera hardware device found on this system.');
      } else {
        setCameraError(`Unable to start camera: ${err.message || 'Unknown camera error'}`);
      }
      setIsCameraActive(false);
    } finally {
      setCameraStarting(false);
    }
  }, [facingMode]);

  // Flip camera front/back
  const switchCameraFacing = async () => {
    const nextFacing = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(nextFacing);
    if (isCameraActive) {
      await startCamera(nextFacing);
    }
  };

  // Handle mode switch between Upload and Camera
  const handleModeSwitch = (mode) => {
    setSourceMode(mode);
    setSearchParams(mode === 'camera' ? { mode: 'camera' } : {});
    setError(null);
    if (mode === 'upload') {
      stopCamera();
    } else if (mode === 'camera' && !isCameraActive) {
      startCamera();
    }
  };

  // Cleanup on component unmount
  useEffect(() => {
    if (sourceMode === 'camera') {
      startCamera();
    }
    return () => {
      stopCamera();
    };
  }, []);

  const handleDragOver = (e) => {
    e.preventDefault();
    setDragging(true);
  };

  const handleDragLeave = () => setDragging(false);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileSelect = (e) => {
    if (e.target.files && e.target.files[0]) {
      processFile(e.target.files[0]);
    }
  };

  const processFile = (selectedFile) => {
    if (!selectedFile.type.startsWith('image/')) {
      setError('Please upload a valid image file (JPEG, PNG, WEBP).');
      return;
    }
    setError(null);
    setFile(selectedFile);
    setResult(null);
    const objectUrl = URL.createObjectURL(selectedFile);
    setPreview(objectUrl);
  };

  const reset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
    setSampleLoading(null);
    setLastCapturedThumb(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const analyzeImage = async (customFile = null) => {
    const targetFile = customFile || file;
    if (!targetFile) return;

    setAnalyzing(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', targetFile);

    try {
      const res = await api.post('/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setResult(res.data);
    } catch (err) {
      console.error(err);
      setError(err.response?.data?.detail || 'An error occurred during classification.');
    } finally {
      setAnalyzing(false);
      setSampleLoading(null);
    }
  };

  // Capture frame from Live Camera
  const captureFrame = useCallback(async () => {
    if (!videoRef.current || !canvasRef.current || analyzing) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;

    const width = video.videoWidth || 640;
    const height = video.videoHeight || 480;
    if (width === 0 || height === 0) return;

    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, width, height);

    // Trigger visual shutter flash
    setCaptureFlash(true);
    setTimeout(() => setCaptureFlash(false), 200);

    canvas.toBlob(async (blob) => {
      if (!blob) return;
      const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
      const capturedFile = new File([blob], `camera_scan_${timestamp}.jpg`, { type: 'image/jpeg' });
      
      const thumbUrl = URL.createObjectURL(blob);
      setLastCapturedThumb(thumbUrl);
      setFile(capturedFile);
      setPreview(thumbUrl);

      await analyzeImage(capturedFile);
    }, 'image/jpeg', 0.95);
  }, [analyzing]);

  // Auto-Scan interval
  useEffect(() => {
    let timer = null;
    if (autoScan && isCameraActive && !analyzing && sourceMode === 'camera') {
      timer = setInterval(() => {
        captureFrame();
      }, 3500);
    }
    return () => {
      if (timer) clearInterval(timer);
    };
  }, [autoScan, isCameraActive, analyzing, sourceMode, captureFrame]);

  const loadSample = async (sampleType) => {
    setSampleLoading(sampleType);
    setError(null);
    setResult(null);

    try {
      const sampleUrl = `${ServerUrl}/samples/sample_${sampleType.toLowerCase()}_1.jpg`;
      const response = await fetch(sampleUrl);
      if (!response.ok) {
        throw new Error('Failed to fetch sample image.');
      }
      const blob = await response.blob();
      const sampleFile = new File([blob], `sample_${sampleType.toLowerCase()}.jpg`, { type: 'image/jpeg' });
      
      setFile(sampleFile);
      setPreview(URL.createObjectURL(blob));
      await analyzeImage(sampleFile);
    } catch (err) {
      console.error('Error loading sample:', err);
      setError(`Could not load ${sampleType} sample image. Please try uploading manually.`);
      setSampleLoading(null);
    }
  };

  const getGradeInfo = (predictedClass) => {
    switch (predictedClass) {
      case 'Ripen':
        return {
          title: 'Ripen Papaya',
          description: 'Papaya classified as ripen.',
          bg: 'bg-amber-50 text-amber-800 border-amber-200',
          badgeBg: 'bg-amber-500 text-white',
          border: 'border-amber-500/30',
          glow: 'shadow-glow-amber',
          icon: <CheckCircle2 className="text-amber-600" size={24} />
        };
      case 'Unripen':
        return {
          title: 'Unripen Papaya',
          description: 'Papaya classified as unripen.',
          bg: 'bg-emerald-50 text-emerald-800 border-emerald-200',
          badgeBg: 'bg-emerald-600 text-white',
          border: 'border-emerald-500/30',
          glow: 'shadow-glow-emerald',
          icon: <Clock className="text-emerald-600" size={24} />
        };
      case 'Defective':
      default:
        return {
          title: 'Defective Papaya',
          description: 'Papaya classified as defective.',
          bg: 'bg-rose-50 text-rose-800 border-rose-200',
          badgeBg: 'bg-rose-600 text-white',
          border: 'border-rose-500/30',
          glow: 'shadow-glow-rose',
          icon: <AlertTriangle className="text-rose-600" size={24} />
        };
    }
  };

  const gradeInfo = result ? getGradeInfo(result.predicted_class) : null;

  return (
    <div className="max-w-6xl mx-auto space-y-8 pb-12">
      {/* Hidden Canvas for Camera Frame Capture */}
      <canvas ref={canvasRef} className="hidden" />

      {/* Header Banner */}
      <div className="text-center space-y-2 relative">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-orange-100 text-orange-800 text-xs font-bold uppercase tracking-wider mb-1 border border-orange-200">
          <Sparkles size={14} className="text-orange-600" />
          High-Precision Papaya Neural Vision Engine
        </div>
        <h1 className="text-3xl md:text-4xl font-black text-slate-800 tracking-tight">
          Papaya Ripen, Unripen &amp; Defective Classifier
        </h1>
        <p className="text-slate-600 max-w-xl mx-auto text-sm md:text-base font-medium">
          Scan papaya produce using your live camera or upload photos to classify it as ripen, unripen, or defective.
        </p>
      </div>

      {/* Quick 1-Click Verification Bar */}
      <div className="glass-card p-4 flex flex-col sm:flex-row items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs font-bold text-slate-700">
          <Activity size={16} className="text-orange-600" />
          <span>Quick 1-Click Papaya Samples:</span>
        </div>
        <div className="flex items-center gap-2 flex-wrap justify-center">
          <button 
            onClick={() => loadSample('Unripen')}
            disabled={analyzing}
            className="btn-sample bg-emerald-50 text-emerald-800 border-emerald-200 hover:bg-emerald-100 disabled:opacity-50"
          >
            {sampleLoading === 'Unripen' ? <Loader2 size={13} className="animate-spin" /> : <CheckCircle2 size={13} />}
            Test Unripen
          </button>
          <button 
            onClick={() => loadSample('Ripen')}
            disabled={analyzing}
            className="btn-sample bg-amber-50 text-amber-800 border-amber-200 hover:bg-amber-100 disabled:opacity-50"
          >
            {sampleLoading === 'Ripen' ? <Loader2 size={13} className="animate-spin" /> : <Clock size={13} />}
            Test Ripen
          </button>
          <button 
            onClick={() => loadSample('Defective')}
            disabled={analyzing}
            className="btn-sample bg-rose-50 text-rose-800 border-rose-200 hover:bg-rose-100 disabled:opacity-50"
          >
            {sampleLoading === 'Defective' ? <Loader2 size={13} className="animate-spin" /> : <AlertTriangle size={13} />}
            Test Defective
          </button>
        </div>
      </div>

      {/* Main Grid: Upload/Camera & Inspection Area */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Left Column: Input Switcher & Viewfinder (5 cols) */}
        <div className="lg:col-span-5 space-y-4">
          
          {/* Source Mode Tabs: File Upload vs Live Camera */}
          <div className="bg-orange-100/70 p-1 rounded-2xl flex gap-1 shadow-inner border border-orange-200/60">
            <button
              type="button"
              onClick={() => handleModeSwitch('upload')}
              className={clsx(
                "flex-1 py-2.5 px-3 rounded-xl text-xs font-bold transition-all flex items-center justify-center gap-2",
                sourceMode === 'upload'
                  ? "bg-white text-orange-950 shadow-sm border border-orange-100"
                  : "text-slate-600 hover:text-slate-900 hover:bg-white/40"
              )}
            >
              <UploadCloud size={16} className="text-orange-600" />
              Upload Papaya
            </button>
            <button
              type="button"
              onClick={() => handleModeSwitch('camera')}
              className={clsx(
                "flex-1 py-2.5 px-3 rounded-xl text-xs font-bold transition-all flex items-center justify-center gap-2",
                sourceMode === 'camera'
                  ? "bg-gradient-to-r from-orange-600 to-amber-600 text-white shadow-md shadow-orange-600/20"
                  : "text-slate-600 hover:text-slate-900 hover:bg-white/40"
              )}
            >
              <Camera size={16} />
              Live Scanner
              {isCameraActive && (
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
              )}
            </button>
          </div>

          {/* MODE 1: FILE UPLOAD CONTAINER */}
          {sourceMode === 'upload' && (
            <div 
              className={clsx(
                "relative rounded-2xl p-6 text-center transition-all duration-300 h-96 flex flex-col items-center justify-center overflow-hidden border-2",
                preview ? "border-transparent bg-slate-900" : "bg-white/90 backdrop-blur-md shadow-glass",
                dragging ? "border-orange-500 bg-orange-500/10 scale-[1.01]" : (!preview ? "border-dashed border-orange-200 hover:border-orange-500 hover:bg-orange-50/20 cursor-pointer" : "")
              )}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => !preview && fileInputRef.current?.click()}
            >
              <input 
                type="file" 
                className="hidden" 
                ref={fileInputRef} 
                accept="image/*" 
                onChange={handleFileSelect}
              />

              {preview ? (
                <div className="relative w-full h-full group flex items-center justify-center">
                  <img 
                    src={preview} 
                    alt="Papaya Preview" 
                    className="max-h-full max-w-full object-contain rounded-xl shadow-lg transition-transform duration-300 group-hover:scale-105" 
                  />
                  
                  {analyzing && (
                    <>
                      <div className="scanner-line animate-laser"></div>
                      <div className="absolute inset-0 bg-orange-500/10 backdrop-blur-[1px] pointer-events-none"></div>
                    </>
                  )}

                  {!analyzing && (
                    <div className="absolute inset-0 bg-slate-950/60 opacity-0 group-hover:opacity-100 transition-opacity rounded-xl flex items-center justify-center gap-3 backdrop-blur-sm">
                      <button 
                        className="bg-white text-slate-800 hover:bg-orange-50 px-4 py-2 rounded-xl text-xs font-bold shadow-md transition-transform active:scale-95 flex items-center gap-1.5"
                        onClick={(e) => { e.stopPropagation(); reset(); }}
                      >
                        <RefreshCw size={14} /> Replace
                      </button>
                    </div>
                  )}

                  <div className="absolute bottom-2 left-2 px-2.5 py-1 rounded-lg bg-black/60 backdrop-blur-md text-white text-[11px] font-mono">
                    {file?.name || 'Papaya Sample'}
                  </div>
                </div>
              ) : (
                <div className="flex flex-col items-center space-y-3">
                  <div className="w-16 h-16 rounded-2xl bg-gradient-to-tr from-orange-100 to-amber-50 border border-orange-200/60 flex items-center justify-center text-orange-600 shadow-sm group-hover:scale-110 transition-transform duration-300">
                    <UploadCloud size={30} />
                  </div>
                  <div>
                    <h3 className="text-base font-bold text-slate-800 mb-0.5">Drag &amp; drop papaya photo</h3>
                    <p className="text-xs text-slate-500">Supports high-res JPG, PNG, and WEBP formats</p>
                  </div>
                  <span className="text-xs font-semibold px-3 py-1 rounded-full bg-orange-50 text-orange-800 border border-orange-200">
                    Click to browse filesystem
                  </span>
                </div>
              )}
            </div>
          )}

          {/* MODE 2: LIVE CAMERA VIEWFINDER */}
          {sourceMode === 'camera' && (
            <div className="relative rounded-2xl bg-slate-950 h-96 flex flex-col items-center justify-center overflow-hidden border-2 border-slate-800 shadow-2xl">
              
              {/* Shutter flash animation effect */}
              {captureFlash && (
                <div className="absolute inset-0 bg-white z-40 pointer-events-none animate-out fade-out duration-200"></div>
              )}

              {/* State A: Camera Inactive or Error */}
              {!isCameraActive && (
                <div className="flex flex-col items-center text-center p-6 space-y-4 max-w-sm">
                  {cameraError ? (
                    <>
                      <div className="w-14 h-14 rounded-2xl bg-rose-500/20 border border-rose-500/40 flex items-center justify-center text-rose-400">
                        <AlertCircle size={28} />
                      </div>
                      <div className="space-y-1">
                        <h4 className="font-bold text-white text-sm">Camera Hardware Notice</h4>
                        <p className="text-xs text-slate-300 leading-relaxed">{cameraError}</p>
                      </div>
                      <div className="flex gap-2">
                        <button 
                          onClick={() => startCamera()} 
                          className="btn-primary py-2 px-4 text-xs font-bold"
                        >
                          <RefreshCw size={14} /> Retry Camera
                        </button>
                        <button 
                          onClick={() => handleModeSwitch('upload')} 
                          className="btn-secondary py-2 px-4 text-xs font-bold"
                        >
                          Switch to Upload
                        </button>
                      </div>
                    </>
                  ) : (
                    <>
                      <div className="w-16 h-16 rounded-2xl bg-orange-500/20 border border-orange-500/30 flex items-center justify-center text-orange-400 shadow-glow-papaya">
                        <Camera size={32} />
                      </div>
                      <div className="space-y-1">
                        <h4 className="font-bold text-white text-base">Live Papaya Camera Scanner</h4>
                        <p className="text-xs text-slate-400 leading-relaxed">
                          Inspect papaya directly via webcam or mobile camera. Align papaya in the viewfinder to detect ripeness stage and surface anthracnose defects.
                        </p>
                      </div>
                      <button
                        onClick={() => startCamera()}
                        disabled={cameraStarting}
                        className="btn-primary py-2.5 px-5 text-xs font-bold w-full"
                      >
                        {cameraStarting ? (
                          <>
                            <Loader2 size={16} className="animate-spin" />
                            Connecting Hardware Stream...
                          </>
                        ) : (
                          <>
                            <Video size={16} />
                            Start Live Papaya Scanner
                          </>
                        )}
                      </button>
                    </>
                  )}
                </div>
              )}

              {/* State B: Active Live Camera Video Stream */}
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className={clsx(
                  "w-full h-full object-cover transition-opacity duration-300",
                  isCameraActive ? "opacity-100" : "opacity-0 absolute pointer-events-none"
                )}
              />

              {/* Overlay HUD (Active Stream) */}
              {isCameraActive && (
                <>
                  {/* Top HUD Controls */}
                  <div className="absolute top-3 left-3 right-3 flex items-center justify-between z-20 pointer-events-auto">
                    <div className="flex items-center gap-2">
                      <span className="px-2.5 py-1 rounded-full bg-rose-600/90 text-white text-[10px] font-black uppercase tracking-wider flex items-center gap-1.5 shadow-md backdrop-blur-sm">
                        <span className="w-2 h-2 rounded-full bg-white animate-pulse"></span>
                        LIVE
                      </span>
                      {autoScan && (
                        <span className="px-2 py-1 rounded-full bg-orange-600/90 text-white text-[10px] font-bold flex items-center gap-1 shadow-md backdrop-blur-sm">
                          <Radio size={11} className="animate-pulse text-white" />
                          Auto-Grading
                        </span>
                      )}
                    </div>

                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={switchCameraFacing}
                        className="w-8 h-8 rounded-full bg-black/60 hover:bg-black/80 text-white flex items-center justify-center backdrop-blur-md border border-white/20 transition-transform active:scale-95"
                        title="Switch Front/Back Camera"
                      >
                        <SwitchCamera size={15} />
                      </button>
                      <button
                        type="button"
                        onClick={stopCamera}
                        className="w-8 h-8 rounded-full bg-black/60 hover:bg-rose-600/80 text-white flex items-center justify-center backdrop-blur-md border border-white/20 transition-transform active:scale-95"
                        title="Stop Camera Stream"
                      >
                        <VideoOff size={14} />
                      </button>
                    </div>
                  </div>

                  {/* Viewfinder Reticle & Target Guide */}
                  <div className="absolute inset-0 flex items-center justify-center pointer-events-none z-10">
                    <div className="relative w-52 h-52 sm:w-60 sm:h-60 rounded-3xl">
                      {/* Holographic Corners */}
                      <div className="absolute top-0 left-0 w-8 h-8 border-t-4 border-l-4 border-orange-400 rounded-tl-xl shadow-glow-papaya"></div>
                      <div className="absolute top-0 right-0 w-8 h-8 border-t-4 border-r-4 border-orange-400 rounded-tr-xl shadow-glow-papaya"></div>
                      <div className="absolute bottom-0 left-0 w-8 h-8 border-b-4 border-l-4 border-orange-400 rounded-bl-xl shadow-glow-papaya"></div>
                      <div className="absolute bottom-0 right-0 w-8 h-8 border-b-4 border-r-4 border-orange-400 rounded-br-xl shadow-glow-papaya"></div>
                      
                      {/* Center Crosshair Dot */}
                      <div className="absolute inset-0 flex items-center justify-center">
                        <div className="w-2.5 h-2.5 rounded-full bg-orange-400/80 ring-4 ring-orange-400/30"></div>
                      </div>

                      {/* Animated Laser Scanning Bar */}
                      {(analyzing || autoScan) && (
                        <div className="scanner-line animate-laser"></div>
                      )}

                      {/* Alignment Pill */}
                      <div className="absolute -bottom-8 left-0 right-0 text-center">
                        <span className="text-[10px] font-bold text-slate-200 bg-black/70 backdrop-blur-md px-2.5 py-1 rounded-full border border-white/10 shadow-lg">
                          Align papaya within target zone
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* Bottom Camera Action Bar */}
                  <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between z-20 pointer-events-auto">
                    {/* Auto-Scan Toggle */}
                    <button
                      type="button"
                      onClick={() => setAutoScan(!autoScan)}
                      className={clsx(
                        "px-3 py-1.5 rounded-xl text-xs font-bold transition-all flex items-center gap-1.5 backdrop-blur-md border",
                        autoScan 
                          ? "bg-orange-600 text-white border-orange-400 shadow-md shadow-orange-900/40" 
                          : "bg-black/60 text-slate-200 border-white/20 hover:bg-black/80"
                      )}
                    >
                      <RefreshCw size={13} className={autoScan ? "animate-spin" : ""} />
                      <span>{autoScan ? "Auto-Scan ON" : "Auto-Scan"}</span>
                    </button>

                    {/* Central Capture Shutter Trigger */}
                    <button
                      type="button"
                      onClick={() => captureFrame()}
                      disabled={analyzing}
                      className="w-14 h-14 rounded-full border-4 border-white/90 bg-gradient-to-tr from-orange-600 to-amber-500 hover:from-orange-500 hover:to-amber-400 active:scale-90 transition-all flex items-center justify-center text-white shadow-2xl shadow-orange-950/80 group disabled:opacity-50"
                      title="Capture and Detect Papaya"
                    >
                      {analyzing ? (
                        <Loader2 size={24} className="animate-spin text-white" />
                      ) : (
                        <div className="w-7 h-7 rounded-full bg-white/25 flex items-center justify-center group-hover:scale-110 transition-transform">
                          <Camera size={18} className="text-white" />
                        </div>
                      )}
                    </button>

                    {/* Thumbnail of last capture */}
                    {lastCapturedThumb ? (
                      <div className="w-10 h-10 rounded-xl overflow-hidden border-2 border-white/60 shadow-md">
                        <img src={lastCapturedThumb} alt="Last Snapshot" className="w-full h-full object-cover" />
                      </div>
                    ) : (
                      <div className="w-10 h-10 rounded-xl bg-black/40 border border-white/10 flex items-center justify-center text-slate-400">
                        <Eye size={16} />
                      </div>
                    )}
                  </div>
                </>
              )}

            </div>
          )}

          {/* Error Banner */}
          {error && (
            <div className="bg-rose-50 text-rose-700 p-4 rounded-xl flex items-start gap-3 text-xs font-semibold border border-rose-200 animate-in fade-in">
              <AlertCircle size={18} className="shrink-0 text-rose-500 mt-0.5" />
              <div>
                <p className="font-bold">Inspection Notice</p>
                <p className="text-rose-600">{error}</p>
              </div>
            </div>
          )}

          {/* Primary Action Buttons (File Upload Mode) */}
          {sourceMode === 'upload' && (
            <div className="flex gap-3">
              <button 
                className="btn-primary flex-1 h-12 text-sm font-bold"
                disabled={!file || analyzing || !!result}
                onClick={() => analyzeImage()}
              >
                {analyzing ? (
                  <>
                    <Loader2 className="animate-spin" size={18} />
                    Classifying papaya image...
                  </>
                ) : (
                  <>
                    <Zap size={18} /> Classify Papaya
                  </>
                )}
              </button>
              {result && (
                <button onClick={reset} className="btn-secondary h-12 px-5 text-sm font-bold">
                  <RefreshCw size={16} /> New Inspection
                </button>
              )}
            </div>
          )}

          {/* Live Camera Instructions Footnote */}
          {sourceMode === 'camera' && (
            <div className="p-3 bg-slate-100/80 rounded-xl border border-slate-200/80 flex items-center justify-between text-xs text-slate-600">
              <div className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-emerald-500"></span>
                <span>Powered by the classifier selected from validation metrics.</span>
              </div>
              {isCameraActive && (
                <span className="font-mono text-[10px] text-slate-400">HD Stream Active</span>
              )}
            </div>
          )}

        </div>

        {/* Right Column: Dynamic Analysis Dashboard (7 cols) */}
        <div className="lg:col-span-7">
          <div className={clsx(
            "glass-card p-6 min-h-96 flex flex-col justify-between border-2 transition-all duration-500",
            gradeInfo ? `${gradeInfo.border} ${gradeInfo.glow}` : "border-slate-200"
          )}>
            
            {/* Awaiting State */}
            {!result && !analyzing && (
              <div className="flex flex-col items-center justify-center my-auto py-16 text-slate-400 text-center space-y-4">
                <div className="w-20 h-20 rounded-2xl bg-orange-50 border-2 border-orange-200/70 border-dashed flex items-center justify-center text-orange-400">
                  {sourceMode === 'camera' ? <Camera size={36} /> : <ImageIcon size={36} />}
                </div>
                <div>
                  <h3 className="font-bold text-slate-700 text-base mb-1">
                    {sourceMode === 'camera' ? 'Awaiting Live Papaya Capture' : 'Awaiting Papaya Inspection Photo'}
                  </h3>
                  <p className="text-xs text-slate-500 max-w-sm">
                    {sourceMode === 'camera'
                      ? 'Point camera at papaya and click the shutter button or turn on Auto-Scan for real-time grading.'
                      : 'Select a verification sample above or drop a papaya photo to generate deep learning grading metrics.'}
                  </p>
                </div>
              </div>
            )}

            {/* Analyzing State */}
            {analyzing && (
              <div className="flex flex-col items-center justify-center my-auto py-16 text-center space-y-4">
                <div className="relative">
                  <div className="w-16 h-16 rounded-full border-4 border-orange-200 border-t-orange-600 animate-spin flex items-center justify-center"></div>
                  <div className="absolute inset-0 flex items-center justify-center text-orange-600">
                    <Sparkles size={20} className="animate-pulse" />
                  </div>
                </div>
                <div className="space-y-1">
                  <h3 className="font-bold text-slate-800 text-lg">Analyzing Papaya Features...</h3>
                  <p className="text-xs text-slate-500">
                    Extracting chromatic HSV profiles, surface anthracnose lesions, and ripeness convolutions
                  </p>
                </div>
              </div>
            )}

            {/* Result State */}
            {result && gradeInfo && (
              <div className="space-y-6 animate-in fade-in zoom-in-95 duration-400">
                {/* Top Badge & Confidence Header */}
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-5 border-b border-slate-100">
                  <div className="flex items-center gap-3">
                    <div className={clsx("p-3 rounded-2xl border", gradeInfo.bg)}>
                      {gradeInfo.icon}
                    </div>
                    <div>
                      <div className="flex items-center gap-2">
                        <span className={clsx("text-xs font-extrabold px-2.5 py-0.5 rounded-full uppercase tracking-wider", gradeInfo.badgeBg)}>
                          Papaya classification
                        </span>
                        <span className="text-xs font-bold text-slate-400 uppercase tracking-wider">Quality Categorization</span>
                      </div>
                      <h2 className="text-2xl font-extrabold text-slate-800 tracking-tight mt-0.5">
                        {result.predicted_class}
                      </h2>
                    </div>
                  </div>

                  <div className="sm:text-right bg-slate-50 sm:bg-transparent p-3 sm:p-0 rounded-xl border sm:border-0 border-slate-100">
                    <p className="text-xs font-bold text-slate-400 uppercase tracking-wider">Detection Confidence</p>
                    <p className="text-3xl font-extrabold text-slate-900 tracking-tight">
                      {(result.confidence_score * 100).toFixed(1)}%
                    </p>
                  </div>
                </div>

                {/* Handcrafted Visual Features */}
                <div className="space-y-3.5">
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                      <BarChart2 size={15} className="text-emerald-600" />
                      Morphological Quality Indicators
                    </h3>
                    <span className="text-[11px] font-semibold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded-md border border-emerald-200/60">
                      CV Metrics
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    <MetricCard 
                      label="Color Spectrum" 
                      score={result.color_score} 
                      desc={result.predicted_class === 'Ripen' ? 'Ripen class' : result.predicted_class === 'Unripen' ? 'Unripen class' : 'Defective class'}
                    />
                    <MetricCard 
                      label="Surface Texture" 
                      score={result.texture_score} 
                      desc={result.predicted_class === 'Defective' ? 'Surface Rot / Softening' : 'Firm Smooth Skin'}
                    />
                    <MetricCard 
                      label="Contour & Morphology" 
                      score={result.shape_score} 
                      desc="Symmetry & Structural Integrity"
                    />
                  </div>
                </div>

                {/* Quality & Storage Recommendation */}
                <div className={clsx("p-4 rounded-xl border flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs", gradeInfo.bg)}>
                  <div className="space-y-1">
                    <p className="font-bold text-slate-800 flex items-center gap-1.5">
                      <Info size={15} /> Classification:
                    </p>
                    <p className="text-slate-600 font-medium">{gradeInfo.description}</p>
                  </div>
                </div>

                {/* Metadata Footer */}
                <div className="pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                  <div className="flex items-center gap-1.5 font-medium">
                    <Clock size={13} /> Inference Latency: {result.processing_time_ms}ms
                  </div>
                  <div className="font-mono text-[10px] bg-slate-100 px-2 py-0.5 rounded text-slate-500">
                    Classifier: {result.model_name || 'Selected model'} • ID: {result.id?.split('-')[0] || 'LIVE'}
                  </div>
                </div>

              </div>
            )}

          </div>
        </div>

      </div>
    </div>
  );
}

function MetricCard({ label, score, desc }) {
  const percent = Math.min(Math.max(score * 100, 0), 100);
  return (
    <div className="p-3.5 rounded-xl bg-slate-50/80 border border-slate-200/80 space-y-2">
      <div className="flex justify-between items-center text-xs">
        <span className="font-bold text-slate-700">{label}</span>
        <span className="font-extrabold text-emerald-800">{percent.toFixed(0)}%</span>
      </div>
      <div className="h-1.5 w-full bg-slate-200 rounded-full overflow-hidden">
        <div 
          className="h-full bg-gradient-to-r from-emerald-600 to-teal-500 rounded-full transition-all duration-1000 ease-out"
          style={{ width: `${percent}%` }}
        ></div>
      </div>
      <p className="text-[10px] font-medium text-slate-500 truncate">{desc}</p>
    </div>
  );
}
