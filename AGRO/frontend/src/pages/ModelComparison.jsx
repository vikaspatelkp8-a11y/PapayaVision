import { useState, useEffect, useCallback } from 'react';
import { 
  BarChart3, Zap, Cpu, Sparkles, CheckCircle2, 
  Layers, Award, ArrowUpRight, TrendingUp, TrendingDown,
  Activity, ShieldCheck, Scale, Check, Download, Image as ImageIcon,
  ExternalLink, Eye, RefreshCw
} from 'lucide-react';
import { 
  BarChart, Bar, LineChart, Line, AreaChart, Area, XAxis, YAxis, 
  CartesianGrid, Tooltip, ResponsiveContainer, Legend 
} from 'recharts';
import api from '../api';
import clsx from 'clsx';

const MODEL_THEMES = {
  efficientnetv2_b2: {
    chart: '#059669',
    value: 'text-emerald-700',
    heading: 'text-emerald-800',
    panel: 'bg-emerald-50/40 border-emerald-200/80',
    divider: 'border-emerald-200',
    tone: 'emerald',
  },
  mobilenet_v2: {
    chart: '#0284c7',
    value: 'text-sky-700',
    heading: 'text-sky-800',
    panel: 'bg-sky-50/40 border-sky-200/80',
    divider: 'border-sky-200',
    tone: 'sky',
  },
  baseline_cnn: {
    chart: '#d97706',
    value: 'text-amber-700',
    heading: 'text-amber-800',
    panel: 'bg-amber-50/40 border-amber-200/80',
    divider: 'border-amber-200',
    tone: 'amber',
  },
};

export default function ModelComparison() {
  const [modelData, setModelData] = useState(null);
  const [metricGraphs, setMetricGraphs] = useState([]);
  const [fiveFoldEvaluation, setFiveFoldEvaluation] = useState(null);
  const [fiveFoldComparison, setFiveFoldComparison] = useState(null);
  const [fiveFoldEvaluationError, setFiveFoldEvaluationError] = useState('');
  const [loading, setLoading] = useState(true);
  const [activeMetricTab, setActiveMetricTab] = useState('f1'); // 'f1', 'precision', 'recall'
  const [lossMode, setLossMode] = useState('val_loss'); // 'train_loss' or 'val_loss'
  const [previewGraph, setPreviewGraph] = useState(null);

  const fetchComparisonData = useCallback(async () => {
    try {
      setLoading(true);
      const res = await api.get('/models');
      setModelData(res.data);
    } catch (err) {
      console.error('Failed to load model comparison data', err);
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchMetricGraphs = useCallback(async () => {
    try {
      const res = await api.get('/metric-graphs');
      setMetricGraphs(res.data || []);
    } catch (err) {
      console.warn('Could not fetch metric graphs list', err);
    }
  }, []);

  const fetchFiveFoldEvaluation = useCallback(async () => {
    try {
      const [res, comparisonRes] = await Promise.all([
        api.get('/five-fold-evaluation'),
        api.get('/five-fold-comparison'),
      ]);
      if (res.status !== 202) {
        setFiveFoldEvaluation(res.data);
      }
      if (comparisonRes.status !== 202) {
        setFiveFoldComparison(comparisonRes.data);
      }
      if (res.status !== 202 || comparisonRes.status !== 202) {
        setFiveFoldEvaluationError('');
      }
      fetchMetricGraphs();
    } catch (err) {
      if (err.response?.status !== 404) {
        console.error('Failed to load fresh five-fold evaluation results', err);
        const detail = err.response?.data?.detail;
        setFiveFoldEvaluationError(
          typeof detail === 'string' ? detail : 'Could not load fresh five-fold evaluation results.'
        );
      }
    }
  }, [fetchMetricGraphs]);

  useEffect(() => {
    fetchComparisonData();
    fetchMetricGraphs();
    fetchFiveFoldEvaluation();
    const pollId = window.setInterval(fetchFiveFoldEvaluation, 30000);
    return () => window.clearInterval(pollId);
  }, [fetchComparisonData, fetchMetricGraphs, fetchFiveFoldEvaluation]);

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center h-96 space-y-4">
        <div className="animate-spin rounded-full h-12 w-12 border-4 border-emerald-200 border-t-emerald-700"></div>
        <p className="text-xs font-bold text-slate-500 uppercase tracking-wider">
          Loading model evaluation metrics...
        </p>
      </div>
    );
  }

  const modelList = Object.entries(modelData?.models || {}).map(([id, model]) => ({
    id,
    model,
    name: model.name || id,
    theme: MODEL_THEMES[id] || MODEL_THEMES.baseline_cnn,
  }));
  const activeModelId = modelData?.best_model?.id;
  const activeModel = modelData?.models?.[activeModelId];
  const activeModelName = modelData?.best_model?.name || 'Not available';
  const datasetSummary = modelData?.dataset_summary || {};
  const activeDashboard = metricGraphs.find((graph) => graph.filename === `${activeModelId}_metrics.png`);
  const crossValidationMetricColumns = [
    { key: 'accuracy', label: 'Accuracy' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall', label: 'Recall' },
    { key: 'f1', label: 'F1' },
  ];

  // 1. Loss and Accuracy Curves Data
  const epochs = modelList.find(({ model }) => model.history?.epochs?.length)?.model.history.epochs || [];
  const getModelValues = (getValue) => modelList.map(({ id, model, name, theme }) => ({
    id,
    name,
    value: getValue(model),
    color: theme.value,
  }));
  const lossCurveData = epochs.map((ep, idx) => ({
    epoch: `Epoch ${ep}`,
    ...Object.fromEntries(modelList.map(({ name, model }) => [
      name,
      lossMode === 'train_loss' ? model.history?.train_loss?.[idx] : model.history?.val_loss?.[idx],
    ])),
  }));

  const accuracyCurveData = epochs.map((ep, idx) => ({
    epoch: `Epoch ${ep}`,
    ...Object.fromEntries(modelList.map(({ name, model }) => [name, model.history?.val_acc?.[idx]])),
  }));

  // 2. Class Comparison Data
  const classes = modelData?.classes || ['Ripen', 'Unripen', 'Defective'];
  const perClassBarData = classes.map(c => {
    return {
      name: c,
      ...Object.fromEntries(modelList.map(({ name, model }) => [
        name,
        Math.round((model.per_class?.[c]?.[activeMetricTab] ?? 0) * 100),
      ])),
    };
  });

  // 3. Overall classifier benchmarks
  const benchmarkData = [
    {
      metric: 'Accuracy (%)',
      ...Object.fromEntries(modelList.map(({ name, model }) => [name, model.accuracy_pct ?? 0])),
    },
    {
      metric: 'Macro F1 (%)',
      ...Object.fromEntries(modelList.map(({ name, model }) => [
        name,
        Math.round((model.macro_f1 ?? 0) * 100),
      ])),
    },
    {
      metric: 'Weighted F1 (%)',
      ...Object.fromEntries(modelList.map(({ name, model }) => [
        name,
        Math.round((model.weighted_f1 ?? 0) * 100),
      ])),
    },
  ];

  return (
    <div className="space-y-8 pb-12">
      {/* Header Banner */}
      <div className="text-center space-y-2">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-orange-100 text-orange-800 text-xs font-bold uppercase tracking-wider border border-orange-200">
          <BarChart3 size={14} className="text-orange-600" />
          PapayaVision Model Evaluation Metrics
        </div>
        <h1 className="text-3xl md:text-5xl font-black tracking-tight logo-gradient">
          EfficientNetV2-B2, MobileNetV2, and Baseline CNN
        </h1>
        <p className="text-sm md:text-base text-slate-600 max-w-2xl mx-auto leading-relaxed font-medium">
          Held-out performance, learning curves, and class-wise metrics for all three papaya classifiers.
        </p>
      </div>

      {/* ACTIVE MODEL HERO BANNER */}
      <div className="relative overflow-hidden rounded-3xl bg-gradient-to-r from-stone-950 via-orange-950/85 to-emerald-950 p-8 text-white shadow-2xl border border-orange-500/30">
        <div className="absolute top-0 right-0 -mt-8 -mr-8 opacity-10 pointer-events-none">
          <Award size={240} />
        </div>
        
        <div className="relative z-10 flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div className="space-y-3 max-w-2xl">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-orange-500/20 border border-orange-400/40 text-orange-300 text-xs font-black uppercase tracking-wider">
              <CheckCircle2 size={14} /> Best Held-Out Model
            </div>
            <h2 className="text-2xl md:text-3xl font-extrabold tracking-tight">
              Active Model: <span className="text-orange-400">{activeModelName}</span>
            </h2>
            <p className="text-orange-100/80 text-xs md:text-sm leading-relaxed">
              {modelData?.best_model?.reason || 'Scores are measured on the shared held-out validation split.'}
            </p>
            <div className="flex flex-wrap items-center gap-4 pt-1 text-xs text-orange-200/90 font-medium">
              <span>• {Object.keys(modelData?.models || {}).length} Compared Classifiers</span>
              <span>• {datasetSummary.total_images || 0} Deduplicated Images</span>
              <span>• {datasetSummary.val_size || 0} Held-Out Validation Images</span>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 shrink-0">
            <div className="bg-white/10 backdrop-blur-md p-4 rounded-2xl border border-white/15 text-center">
              <p className="text-[10px] uppercase font-bold text-teal-300">Val Accuracy</p>
              <p className="text-2xl font-black text-white mt-0.5">{activeModel?.accuracy_pct ?? '—'}{activeModel ? '%' : ''}</p>
              <p className="text-[10px] text-slate-300 mt-0.5">Validation split</p>
            </div>
            <div className="bg-white/10 backdrop-blur-md p-4 rounded-2xl border border-white/15 text-center">
              <p className="text-[10px] uppercase font-bold text-teal-300">Macro F1</p>
              <p className="text-2xl font-black text-white mt-0.5">{activeModel?.macro_f1?.toFixed(4) ?? '—'}</p>
              <p className="text-[10px] text-slate-300 mt-0.5">Harmonic Mean</p>
            </div>
            <div className="bg-white/10 backdrop-blur-md p-4 rounded-2xl border border-white/15 text-center col-span-2 sm:col-span-1">
              <p className="text-[10px] uppercase font-bold text-teal-300">Latency</p>
              <p className="text-2xl font-black text-white mt-0.5">{activeModel?.latency_ms ?? '—'}{activeModel ? ' ms' : ''}</p>
              <p className="text-[10px] text-slate-300 mt-0.5">CPU Forward Pass</p>
            </div>
          </div>
        </div>
      </div>

      {/* Metric summary */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiModelCard 
          title="Top Accuracy" 
          values={getModelValues(model => model.accuracy_pct == null ? '—' : `${model.accuracy_pct}%`)}
          desc={`${datasetSummary.val_size || 0} held-out validation images`}
          icon={<Award size={18} />}
        />
        <KpiModelCard 
          title="Macro F1-Score" 
          values={getModelValues(model => model.macro_f1?.toFixed(4) ?? '—')}
          desc="Balanced class discrimination"
          icon={<ShieldCheck size={18} />}
        />
        <KpiModelCard 
          title="Inference Speed" 
          values={getModelValues(model => model.latency_ms == null ? '—' : `${model.latency_ms} ms`)}
          desc="Measured on the current inference device"
          icon={<Zap size={18} />}
        />
        <KpiModelCard 
          title="Parameter Count" 
          values={getModelValues(model => model.params_million == null ? '—' : `${model.params_million} M`)}
          desc="Active model capacity"
          icon={<Cpu size={18} />}
        />
      </div>

      {/* COMPARISON GRAPHS ROW 1: TRAINING HISTORIES */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        
        {/* GRAPH 1: Loss History Curve */}
        <div className="glass-card p-6 flex flex-col justify-between space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-3">
            <div>
              <h3 className="text-base font-extrabold text-slate-800">Loss Convergence Curves</h3>
              <p className="text-xs text-slate-400">Epoch-by-epoch training and validation loss for all classifiers</p>
            </div>
            <div className="flex items-center bg-slate-100 p-1 rounded-xl gap-1">
              <button
                onClick={() => setLossMode('val_loss')}
                className={clsx(
                  "px-2.5 py-1 rounded-lg text-xs font-bold transition-all",
                  lossMode === 'val_loss' ? "bg-white text-emerald-800 shadow-sm" : "text-slate-500 hover:text-slate-800"
                )}
              >
                Validation Loss
              </button>
              <button
                onClick={() => setLossMode('train_loss')}
                className={clsx(
                  "px-2.5 py-1 rounded-lg text-xs font-bold transition-all",
                  lossMode === 'train_loss' ? "bg-white text-emerald-800 shadow-sm" : "text-slate-500 hover:text-slate-800"
                )}
              >
                Training Loss
              </button>
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={lossCurveData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <defs>
                  {modelList.map(({ id, theme }) => (
                    <linearGradient key={id} id={`${id}-loss-gradient`} x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor={theme.chart} stopOpacity={0.25}/>
                      <stop offset="95%" stopColor={theme.chart} stopOpacity={0.0}/>
                    </linearGradient>
                  ))}
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                <XAxis dataKey="epoch" axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#64748b' }} />
                <YAxis axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                <Tooltip
                  contentStyle={{
                    borderRadius: '12px',
                    backgroundColor: 'rgba(255, 255, 255, 0.95)',
                    boxShadow: '0 10px 25px -5px rgba(0,0,0,0.1)',
                    border: '1px solid #e2e8f0',
                    fontSize: '12px',
                    fontWeight: 'bold'
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                {modelList.map(({ id, name, theme }) => (
                  <Area key={id} type="monotone" dataKey={name} stroke={theme.chart} strokeWidth={2.5} fillOpacity={1} fill={`url(#${id}-loss-gradient)`} />
                ))}
              </AreaChart>
            </ResponsiveContainer>
          </div>

          <div className="pt-2 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-500">
            <span>Optimizer: AdamW + Cosine Annealing (T_max=10)</span>
            <span className="text-emerald-700 font-semibold">Trained from the supplied image folders</span>
          </div>
        </div>

        {/* GRAPH 2: Accuracy Progression Curve */}
        <div className="glass-card p-6 flex flex-col justify-between space-y-4">
          <div className="border-b border-slate-100 pb-3">
            <h3 className="text-base font-extrabold text-slate-800">Validation Accuracy Progression</h3>
            <p className="text-xs text-slate-400">Epoch-wise held-out accuracy for all classifiers</p>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={accuracyCurveData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                <XAxis dataKey="epoch" axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#64748b' }} />
                <YAxis domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#94a3b8' }} unit="%" />
                <Tooltip
                  formatter={(val, name) => [`${val}%`, name]}
                  contentStyle={{
                    borderRadius: '12px',
                    backgroundColor: 'rgba(255, 255, 255, 0.95)',
                    boxShadow: '0 10px 25px -5px rgba(0,0,0,0.1)',
                    border: '1px solid #e2e8f0',
                    fontSize: '12px',
                    fontWeight: 'bold'
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                {modelList.map(({ id, name, theme }) => (
                  <Line key={id} type="monotone" dataKey={name} stroke={theme.chart} strokeWidth={2.5} dot={{ r: 4 }} activeDot={{ r: 6 }} />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="pt-2 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-500">
            <span>Validation Split: {datasetSummary.val_size || 0} held-out images</span>
            <span className="text-teal-700 font-semibold">Classifier accuracy by epoch</span>
          </div>
        </div>

      </div>

      {/* COMPARISON GRAPHS ROW 2: CLASS BREAKDOWN & OVERALL BENCHMARKS */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* GRAPH 3: Per-Class Evaluation Metrics (7 cols) */}
        <div className="lg:col-span-7 glass-card p-6 flex flex-col justify-between space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-3">
            <div>
              <h3 className="text-base font-extrabold text-slate-800">Per-Class Quality Discrimination</h3>
              <p className="text-xs text-slate-400">Held-out Ripen, Unripen, and Defective class scores</p>
            </div>
            {/* Metric Tab Selector */}
            <div className="flex items-center bg-slate-100 p-1 rounded-xl gap-1">
              <button
                onClick={() => setActiveMetricTab('f1')}
                className={clsx(
                  "px-2.5 py-1 rounded-lg text-xs font-bold transition-all",
                  activeMetricTab === 'f1' ? "bg-white text-emerald-800 shadow-sm" : "text-slate-500 hover:text-slate-800"
                )}
              >
                F1-Score
              </button>
              <button
                onClick={() => setActiveMetricTab('precision')}
                className={clsx(
                  "px-2.5 py-1 rounded-lg text-xs font-bold transition-all",
                  activeMetricTab === 'precision' ? "bg-white text-emerald-800 shadow-sm" : "text-slate-500 hover:text-slate-800"
                )}
              >
                Precision
              </button>
              <button
                onClick={() => setActiveMetricTab('recall')}
                className={clsx(
                  "px-2.5 py-1 rounded-lg text-xs font-bold transition-all",
                  activeMetricTab === 'recall' ? "bg-white text-emerald-800 shadow-sm" : "text-slate-500 hover:text-slate-800"
                )}
              >
                Recall
              </button>
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perClassBarData} margin={{ top: 15, right: 10, left: -20, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fontSize: 12, fill: '#64748b', fontWeight: 600 }} />
                <YAxis domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#94a3b8' }} unit="%" />
                <Tooltip
                  formatter={(val, name) => [`${val}%`, name]}
                  contentStyle={{
                    borderRadius: '12px',
                    backgroundColor: 'rgba(255, 255, 255, 0.95)',
                    boxShadow: '0 10px 25px -5px rgba(0,0,0,0.1)',
                    border: '1px solid #e2e8f0',
                    fontSize: '12px',
                    fontWeight: 'bold'
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                {modelList.map(({ id, name, theme }) => (
                  <Bar key={id} dataKey={name} fill={theme.chart} radius={[6, 6, 0, 0]} barSize={20} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="pt-2 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-500">
            <span>Active Metric: {activeMetricTab.toUpperCase()} across the three classes</span>
            <span className="text-emerald-700 font-semibold">Scores use the held-out split</span>
          </div>
        </div>

        {/* GRAPH 4: Overall Benchmark Comparison (5 cols) */}
        <div className="lg:col-span-5 glass-card p-6 flex flex-col justify-between space-y-4">
          <div className="border-b border-slate-100 pb-3">
            <h3 className="text-base font-extrabold text-slate-800">Overall Benchmark Scores</h3>
            <p className="text-xs text-slate-400">Head-to-head operational metric indices</p>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={benchmarkData} layout="vertical" margin={{ top: 10, right: 20, left: 20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#f1f5f9" />
                <XAxis type="number" domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                <YAxis dataKey="metric" type="category" axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#475569', fontWeight: 600 }} width={90} />
                <Tooltip
                  contentStyle={{
                    borderRadius: '12px',
                    backgroundColor: 'rgba(255, 255, 255, 0.95)',
                    boxShadow: '0 10px 25px -5px rgba(0,0,0,0.1)',
                    border: '1px solid #e2e8f0',
                    fontSize: '12px',
                    fontWeight: 'bold'
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                {modelList.map(({ id, name, theme }) => (
                  <Bar key={id} dataKey={name} fill={theme.chart} radius={[0, 4, 4, 0]} barSize={8} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="pt-2 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-500">
            <span>Validation scores in percent</span>
            <span className="text-teal-700 font-semibold">Held-out scores by classifier</span>
          </div>
        </div>

      </div>

      {/* Confusion matrices */}
      <section className="glass-card p-6 space-y-5">
        <div className="border-b border-slate-100 pb-3 flex items-center justify-between">
          <div>
            <h3 className="text-base font-extrabold text-slate-800">Confusion Matrices ({datasetSummary.val_size || 0} Validation Images)</h3>
            <p className="text-xs text-slate-400">Held-out predictions versus ground truth for each classifier</p>
          </div>
          <span className="text-xs font-mono font-bold bg-slate-100 text-slate-600 px-3 py-1 rounded-lg">
            Held-out Split
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {modelList.map(({ id, model, name, theme }) => {
            const ModelIcon = Award;
            return (
              <div key={id} className={`space-y-2 p-4 rounded-2xl border ${theme.panel}`}>
                <div className={`flex items-center justify-between text-xs font-bold text-slate-700 border-b ${theme.divider} pb-2`}>
                  <span className={`flex items-center gap-1.5 ${theme.heading} font-extrabold`}>
                    <ModelIcon size={15} /> {name}
                  </span>
                  <span className={`${theme.value} font-mono text-[11px]`}>{model.accuracy_pct ?? '—'}{model.accuracy_pct == null ? '' : '%'} Accuracy</span>
                </div>
                <ConfusionMatrixTable
                  matrix={model.confusion_matrix || []}
                  classes={classes}
                  color={theme.tone}
                />
              </div>
            );
          })}
        </div>
      </section>

      {/* Active classifier architecture */}
      <section className="glass-card p-0 overflow-hidden">
        <div className="p-6 border-b border-slate-100 bg-slate-50/60 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-slate-900 text-white">
              <Layers size={20} />
            </div>
            <div>
              <h2 className="text-lg font-extrabold text-slate-800">Architectural Specifications & Hardware Profiles</h2>
              <p className="text-xs text-slate-400">Technical details of the active trained model</p>
            </div>
          </div>
          <span className="text-xs font-bold bg-white text-slate-600 px-3 py-1 rounded-lg border border-slate-200">
            Best Model: {activeModelName}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-400 uppercase text-[10px] font-bold tracking-wider border-b border-slate-100">
              <tr>
                <th className="px-6 py-3.5">Feature / Specification</th>
                {modelList.map(({ id, name, theme }) => (
                  <th key={id} className={`px-6 py-3.5 ${theme.heading} font-black`}>{name}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-slate-600">
              {[
                ['Architecture Family', model => model.specs?.backbone || model.specs?.architecture],
                ['Attention Mechanism', model => model.specs?.attention],
                ['Parameter Count', model => model.params_million == null ? '—' : `${model.params_million} Million`],
                ['On-Disk Checkpoint Size', model => model.model_size_mb == null ? '—' : `${model.model_size_mb} MB`],
                ['Single Image Latency', model => model.latency_ms == null ? '—' : `${model.latency_ms} ms`],
                ['Primary Deployment Role', model => model.specs?.deployment_target],
              ].map(([label, getValue]) => (
                <tr key={label}>
                  <td className="px-6 py-3.5 font-bold text-slate-800">{label}</td>
                  {modelList.map(({ id, model, theme }) => (
                    <td key={id} className={`px-6 py-3.5 ${theme.value}`}>{getValue(model) || '—'}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="glass-card p-6 space-y-6">
        <div className="border-b border-slate-100 pb-4">
          <div className="flex items-center gap-2">
            <span className="p-2 rounded-xl bg-sky-100 text-sky-800">
              <Activity size={18} />
            </span>
            <h3 className="text-lg font-extrabold text-slate-800">
              Current Five-Fold Cross-Validation
            </h3>
          </div>
          <p className="text-xs text-slate-500 mt-2 leading-relaxed">
            Fresh stratified evaluation of the current dataset. Metrics are mean ± standard deviation across five folds.
          </p>
        </div>

        {fiveFoldEvaluationError ? (
          <p className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-sm text-amber-800">
            {fiveFoldEvaluationError}
          </p>
        ) : !fiveFoldEvaluation ? (
          <div className="flex items-center gap-3 p-4 rounded-xl bg-sky-50 border border-sky-100 text-sm text-sky-800">
            <div className="animate-spin rounded-full h-5 w-5 border-2 border-sky-200 border-t-sky-700 shrink-0"></div>
            <span>Fresh five-fold training is in progress. This page checks for the results automatically.</span>
          </div>
        ) : (
          <>
            <div className="space-y-3">
              <div>
                <h4 className="text-sm font-extrabold text-slate-800">Five-Fold Performance</h4>
                <p className="text-xs text-slate-500 mt-1">
                  {(fiveFoldComparison?.dataset_total_images || fiveFoldEvaluation.dataset_summary?.total_images)?.toLocaleString()} deduplicated samples;
                  metrics are fold mean ± sample standard deviation.
                </p>
              </div>
              <div className="overflow-x-auto rounded-xl border border-slate-200">
                <table className="w-full min-w-[760px] text-xs text-left">
                  <thead className="bg-slate-50 text-slate-500 uppercase text-[10px] font-bold tracking-wider">
                    <tr>
                      <th className="px-4 py-3">Model</th>
                      {crossValidationMetricColumns.map(({ key, label }) => (
                        <th key={key} className="px-4 py-3">{label} (mean ± SD)</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-slate-700">
                    {Object.entries(fiveFoldComparison?.models || fiveFoldEvaluation.models || {}).map(([modelId, result]) => (
                      <tr key={modelId}>
                        <td className="px-4 py-3 font-bold">
                          {result.name}
                          {result.metric_basis && (
                            <span className="block text-[10px] font-normal text-slate-400">
                              {result.metric_basis}
                            </span>
                          )}
                        </td>
                        {crossValidationMetricColumns.map(({ key }) => (
                          <td key={key} className="px-4 py-3">
                            {formatMeanAndStd(result.mean_std?.[key])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {fiveFoldComparison?.metric_definition_note && (
                <p className="text-[11px] text-slate-500">
                  {fiveFoldComparison.metric_definition_note}
                </p>
              )}
            </div>

            <div className="space-y-3">
              <div>
                <h4 className="text-sm font-extrabold text-slate-800">Out-of-Fold Metrics with 95% Bootstrap Confidence Intervals</h4>
                <p className="text-xs text-slate-500 mt-1">
                  Bootstrap percentile intervals from {fiveFoldEvaluation.bootstrap_samples?.toLocaleString()} resamples
                  of available pooled five-fold predictions. Fold-only Kaggle logs do not include pooled predictions.
                </p>
              </div>
              <div className="overflow-x-auto rounded-xl border border-slate-200">
                <table className="w-full min-w-[560px] text-xs text-left">
                  <thead className="bg-slate-50 text-slate-500 uppercase text-[10px] font-bold tracking-wider">
                    <tr>
                      <th className="px-4 py-3">Model</th>
                      <th className="px-4 py-3">Metric</th>
                      <th className="px-4 py-3">Score</th>
                      <th className="px-4 py-3">95% Bootstrap CI</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-slate-700">
                    {Object.entries(fiveFoldEvaluation.models || {}).flatMap(([modelId, result]) => {
                      const scores = result.out_of_fold_metrics;
                      const classNames = Object.keys(fiveFoldEvaluation.dataset_summary?.class_distribution || {});
                      const overallMetrics = [
                        ['Accuracy', 'accuracy'],
                        ['Macro precision', 'macro_precision'],
                        ['Macro recall', 'macro_recall'],
                        ['Macro F1', 'macro_f1'],
                        ['Weighted precision', 'weighted_precision'],
                        ['Weighted recall', 'weighted_recall'],
                        ['Weighted F1', 'weighted_f1'],
                      ];
                      const classMetrics = [
                        ['Precision', 'precision', 'per_class_precision'],
                        ['Recall', 'recall', 'per_class_recall'],
                        ['F1', 'f1', 'per_class_f1'],
                      ];
                      const rows = [
                        ...overallMetrics.map(([label, key]) => ({
                          label,
                          score: scores[key],
                          interval: result.bootstrap_95_ci[key],
                        })),
                        ...classNames.flatMap((className, classIndex) =>
                          classMetrics.map(([label, metric, scoreKey]) => ({
                            label: `${className} ${label}`,
                            score: scores[scoreKey][classIndex],
                            interval: result.bootstrap_95_ci.per_class[metric][classIndex],
                          }))
                        ),
                      ];
                      return rows.map((row, index) => (
                        <tr key={`${modelId}-${row.label}`}>
                          {index === 0 && (
                            <td className="px-4 py-3 font-bold" rowSpan={rows.length}>
                              {result.name}<span className="block text-[10px] text-slate-400 font-normal">{scores.samples.toLocaleString()} samples</span>
                            </td>
                          )}
                          <td className="px-4 py-3">{row.label}</td>
                          <td className="px-4 py-3">{formatPercent(row.score)}</td>
                          <td className="px-4 py-3">{formatInterval(row.interval)}</td>
                        </tr>
                      ));
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </section>

      {/* PNG METRICS & GRAPHS GALLERY SECTION */}
      <section className="glass-card p-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <div className="flex items-center gap-2">
              <span className="p-2 rounded-xl bg-emerald-100 text-emerald-800">
                <ImageIcon size={18} />
              </span>
              <h3 className="text-lg font-extrabold text-slate-800">High-Resolution PNG Metric Graphs</h3>
            </div>
            <p className="text-xs text-slate-500 mt-1">
              Labeled curves, scores, tables, and confusion matrices generated from both models' held-out results.
            </p>
          </div>
          <a
            href={activeDashboard ? `http://127.0.0.1:8000${activeDashboard.url}` : undefined}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-900 text-white hover:bg-slate-800 text-xs font-bold transition-all shadow-md shrink-0"
          >
            <Download size={14} /> Open Best Model Dashboard (PNG)
          </a>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {metricGraphs.length > 0 ? (
            metricGraphs.map((graph) => (
              <div 
                key={graph.filename}
                className="group relative rounded-2xl border border-slate-200/80 bg-white/70 backdrop-blur-sm overflow-hidden hover:shadow-lg transition-all flex flex-col justify-between"
              >
                <div 
                  className="aspect-[16/10] bg-slate-100 relative overflow-hidden cursor-pointer"
                  onClick={() => setPreviewGraph(`http://127.0.0.1:8000${graph.url}`)}
                >
                  <img 
                    src={`http://127.0.0.1:8000${graph.url}`} 
                    alt={graph.title}
                    className="w-full h-full object-cover object-top group-hover:scale-105 transition-transform duration-300"
                    loading="lazy"
                  />
                  <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-2">
                    <span className="px-3 py-1.5 bg-white text-slate-900 text-xs font-bold rounded-lg shadow flex items-center gap-1.5">
                      <Eye size={13} /> Click to Preview
                    </span>
                  </div>
                </div>

                <div className="p-4 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className={clsx(
                      "text-[10px] font-extrabold uppercase px-2 py-0.5 rounded-md",
                      graph.filename.includes('efficientnet') ? "bg-emerald-100 text-emerald-800" :
                      graph.filename.includes('baseline') ? "bg-amber-100 text-amber-800" :
                      graph.filename.includes('mobilenet') ? "bg-sky-100 text-sky-800" :
                      "bg-slate-100 text-slate-800"
                    )}>
                      {graph.category}
                    </span>
                    <span className="text-[10px] font-mono text-slate-400">{graph.size_kb} KB</span>
                  </div>
                  <h4 className="text-xs font-bold text-slate-800 line-clamp-1">{graph.title}</h4>
                  <p className="text-[11px] text-slate-500 line-clamp-2 leading-relaxed">{graph.description}</p>
                </div>

                <div className="p-3 bg-slate-50/60 border-t border-slate-100 flex items-center justify-between">
                  <span className="text-[10px] font-mono text-slate-400 truncate max-w-[160px]">
                    {graph.filename}
                  </span>
                  <a
                    href={`http://127.0.0.1:8000${graph.url}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 text-[11px] font-bold text-emerald-700 hover:text-emerald-900 hover:underline"
                  >
                    Download PNG <ExternalLink size={11} />
                  </a>
                </div>
              </div>
            ))
          ) : (
            <div className="col-span-3 p-8 text-center bg-slate-50 rounded-2xl border border-dashed border-slate-200 text-slate-400 text-xs">
              Loading PNG graphs directory...
            </div>
          )}
        </div>
      </section>

      {/* Lightbox / Preview Modal for Graphs */}
      {previewGraph && (
        <div 
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm p-4 flex items-center justify-center cursor-pointer"
          onClick={() => setPreviewGraph(null)}
        >
          <div className="relative max-w-5xl max-h-[90vh] bg-white rounded-2xl overflow-hidden shadow-2xl p-2" onClick={e => e.stopPropagation()}>
            <div className="flex justify-between items-center px-4 py-2 border-b border-slate-100">
              <span className="text-xs font-bold text-slate-700">Graph Preview (300 DPI High-Resolution)</span>
              <button 
                onClick={() => setPreviewGraph(null)}
                className="px-2 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-xs font-bold text-slate-600"
              >
                Close ✕
              </button>
            </div>
            <div className="p-2 overflow-auto max-h-[80vh]">
              <img src={previewGraph} alt="Graph Preview" className="w-full h-auto rounded-xl object-contain" />
            </div>
            <div className="px-4 py-2 bg-slate-50 border-t border-slate-100 flex justify-end">
              <a 
                href={previewGraph} 
                target="_blank" 
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-700 text-white text-xs font-bold hover:bg-emerald-800"
              >
                <Download size={13} /> Open Full Size
              </a>
            </div>
          </div>
        </div>
      )}

    </div>
  );
}

function formatPercent(value) {
  return `${(value * 100).toFixed(2)}%`;
}

function formatMeanAndStd(summary) {
  if (!summary) {
    return '—';
  }
  return `${formatPercent(summary.mean)} ± ${formatPercent(summary.std)}`;
}

function formatInterval(interval) {
  return interval.map(formatPercent).join(' to ');
}

function KpiModelCard({ title, values, desc, icon }) {
  return (
    <div className="glass-card p-5 space-y-3 relative overflow-hidden">
      <div className="flex items-center justify-between">
        <span className="text-xs font-bold text-slate-400 uppercase tracking-wider">{title}</span>
        <div className="p-2 rounded-xl bg-slate-100 text-slate-700">
          {icon}
        </div>
      </div>
      <div className="space-y-1">
        {values.map(({ id, name, value, color }) => (
          <div key={id} className="flex justify-between items-baseline gap-2 text-xs">
            <span className="text-slate-500 font-medium truncate">{name}:</span>
            <span className={`font-extrabold ${color} font-mono text-sm shrink-0`}>{value}</span>
          </div>
        ))}
      </div>
      <p className="text-[10px] text-slate-400 border-t border-slate-100 pt-2">{desc}</p>
    </div>
  );
}

function ConfusionMatrixTable({ matrix, classes, color }) {
  const diagonalColors = {
    sky: 'bg-sky-100 text-sky-900 border border-sky-300',
    emerald: 'bg-emerald-100 text-emerald-900 border border-emerald-300',
    amber: 'bg-amber-100 text-amber-900 border border-amber-300',
  };
  const diagBg = diagonalColors[color] || diagonalColors.emerald;

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs text-center border-collapse">
        <thead>
          <tr>
            <th className="p-1.5 text-slate-400 font-semibold text-[10px]">True \ Pred</th>
            {classes.map(c => (
              <th key={c} className="p-1.5 font-bold text-slate-700 truncate text-[11px]">{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {classes.map((rowClass, rIdx) => (
            <tr key={rowClass}>
              <td className="p-1.5 font-bold text-slate-700 text-left truncate text-[11px]">{rowClass}</td>
              {classes.map((colClass, cIdx) => {
                const count = matrix[rIdx]?.[cIdx] || 0;
                const isDiag = rIdx === cIdx;
                
                return (
                  <td key={colClass} className="p-1.5">
                    <div className={clsx(
                      "py-1.5 px-2 rounded-xl font-mono font-bold text-xs",
                      isDiag && count > 0 
                        ? diagBg
                        : (count > 0 ? "bg-rose-100 text-rose-800 font-black" : "bg-slate-50 text-slate-300")
                    )}>
                      {count}
                    </div>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
