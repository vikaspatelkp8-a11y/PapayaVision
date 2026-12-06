import { useState, useEffect } from 'react';
import { 
  PieChart, Pie, Cell, Tooltip, ResponsiveContainer, BarChart, 
  Bar, XAxis, YAxis, CartesianGrid 
} from 'recharts';
import { 
  Leaf, Activity, AlertTriangle, Box, ArrowUpRight, 
  Sparkles, ShieldCheck, Clock, ChevronRight, Camera, Video
} from 'lucide-react';
import { Link } from 'react-router-dom';
import api, { ServerUrl } from '../api';

const COLORS = {
  Ripen: '#f59e0b',
  Unripen: '#10b981',
  Defective: '#ef4444',
};

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [recent, setRecent] = useState([]);
  const [bestModelName, setBestModelName] = useState('Best classifier');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchDashboardData = async () => {
      try {
        const [statsRes, resultsRes, modelsRes] = await Promise.all([
          api.get('/stats'),
          api.get('/results?limit=6'),
          api.get('/models')
        ]);
        
        setStats(statsRes.data);
        setRecent(resultsRes.data.data);
        setBestModelName(modelsRes.data?.best_model?.name || 'Best classifier');
      } catch (error) {
        console.error('Failed to fetch dashboard data', error);
      } finally {
        setLoading(false);
      }
    };

    fetchDashboardData();
  }, []);

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center h-80 space-y-3">
        <div className="animate-spin rounded-full h-12 w-12 border-4 border-orange-200 border-t-orange-600"></div>
        <p className="text-xs font-bold text-orange-950 uppercase tracking-wider">Loading PapayaVision AI Metrics...</p>
      </div>
    );
  }

  const defaultStats = stats || {
    total: 0, ripen: 0, unripen: 0, defective: 0,
    ripen_percent: 0, unripen_percent: 0, defective_percent: 0
  };

  const pieData = [
    { name: 'Ripen', value: defaultStats.ripen },
    { name: 'Unripen', value: defaultStats.unripen },
    { name: 'Defective', value: defaultStats.defective },
  ].filter(d => d.value > 0);

  const barData = [
    { name: 'Ripen', count: defaultStats.ripen, fill: COLORS.Ripen },
    { name: 'Unripen', count: defaultStats.unripen, fill: COLORS.Unripen },
    { name: 'Defective', count: defaultStats.defective, fill: COLORS.Defective },
  ];

  return (
    <div className="space-y-8">
      {/* Hero Banner with Tropical Papaya Theme */}
      <div className="relative overflow-hidden rounded-3xl bg-gradient-to-r from-stone-950 via-orange-950/90 to-emerald-950 p-8 text-white shadow-2xl border border-orange-500/25">
        <div className="absolute top-0 right-0 -mt-10 -mr-10 opacity-15 pointer-events-none text-orange-400">
          <Leaf size={280} />
        </div>
        <div className="relative z-10 max-w-2xl space-y-3">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-orange-500/20 border border-orange-400/40 text-orange-300 text-xs font-extrabold uppercase tracking-wider">
            <ShieldCheck size={14} className="text-orange-400" /> {bestModelName} Best Model Online
          </div>
          <h1 className="text-3xl md:text-4xl font-black tracking-tight text-white">
            Papaya Harvest &amp; Quality Dashboard
          </h1>
          <p className="text-orange-100/85 text-sm md:text-base leading-relaxed">
            Classify papaya harvest images as ripen, unripen, or defective with deep learning models.
          </p>
          <div className="pt-2 flex items-center gap-3 flex-wrap">
            <Link 
              to="/classify" 
              className="inline-flex items-center gap-2 bg-gradient-to-r from-orange-500 to-amber-500 hover:from-orange-600 hover:to-amber-600 text-white font-bold px-4 py-2.5 rounded-xl shadow-lg shadow-orange-500/30 transition-transform active:scale-95 text-sm"
            >
              <Camera size={16} /> Classify Papaya
            </Link>
            <Link 
              to="/classify?mode=camera" 
              className="inline-flex items-center gap-2 bg-emerald-600 hover:bg-emerald-500 text-white font-bold px-4 py-2.5 rounded-xl shadow-lg shadow-emerald-600/30 transition-transform active:scale-95 text-sm"
            >
              <Video size={16} /> Live Papaya Scanner
            </Link>
            <Link 
              to="/compare" 
              className="inline-flex items-center gap-1.5 bg-white/10 hover:bg-white/20 text-orange-100 font-semibold px-4 py-2.5 rounded-xl backdrop-blur-sm border border-orange-400/30 transition-colors text-sm"
            >
              Compare Models <ChevronRight size={15} />
            </Link>
            <Link 
              to="/history" 
              className="inline-flex items-center gap-1.5 bg-white/10 hover:bg-white/20 text-white font-semibold px-4 py-2.5 rounded-xl backdrop-blur-sm border border-white/10 transition-colors text-sm"
            >
              Inspection Logs <ChevronRight size={15} />
            </Link>
          </div>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard 
          title="Total Papayas Tested" 
          value={defaultStats.total} 
          subtitle="All recorded samples"
          icon={<Box size={20} />} 
          color="bg-orange-100 text-orange-800 border border-orange-200" 
          badge="Live Log"
        />
        <KpiCard 
          title="Unripen" 
          value={`${defaultStats.unripen_percent}%`} 
          subtitle={`${defaultStats.unripen} unripen papayas`} 
          icon={<Leaf size={20} />} 
          color="bg-emerald-100 text-emerald-800 border border-emerald-200" 
          badge="Unripen"
          badgeColor="bg-emerald-50 text-emerald-700 border-emerald-200"
        />
        <KpiCard 
          title="Ripen" 
          value={`${defaultStats.ripen_percent}%`} 
          subtitle={`${defaultStats.ripen} ripen papayas`} 
          icon={<Activity size={20} />} 
          color="bg-amber-100 text-amber-800 border border-amber-200" 
          badge="Ripen"
          badgeColor="bg-amber-50 text-amber-700 border-amber-200"
        />
        <KpiCard 
          title="Defective" 
          value={`${defaultStats.defective_percent}%`} 
          subtitle={`${defaultStats.defective} defective papayas`} 
          icon={<AlertTriangle size={20} />} 
          color="bg-rose-100 text-rose-800 border border-rose-200" 
          badge="Reject / Discard"
          badgeColor="bg-rose-50 text-rose-700 border-rose-200"
        />
      </div>

      {/* Analytics Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* Class Distribution Donut */}
        <div className="glass-card p-6 lg:col-span-1 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-2">
              <h2 className="text-base font-extrabold text-slate-800">Papaya Quality Distribution</h2>
              <span className="text-[10px] font-bold bg-orange-100 text-orange-800 border border-orange-200 px-2 py-0.5 rounded">All-Time</span>
            </div>
            <p className="text-xs text-slate-500 mb-4">Distribution of ripen, unripen, and defective papayas</p>
          </div>

          <div className="h-56 relative flex items-center justify-center">
            {pieData.length === 0 ? (
              <div className="text-center text-slate-400 text-xs font-semibold">
                No inspection data yet
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    cx="50%"
                    cy="50%"
                    innerRadius={55}
                    outerRadius={80}
                    paddingAngle={4}
                    dataKey="value"
                  >
                    {pieData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={COLORS[entry.name]} />
                    ))}
                  </Pie>
                  <Tooltip 
                    contentStyle={{ 
                      borderRadius: '12px', 
                      backgroundColor: 'rgba(255, 255, 255, 0.95)',
                      boxShadow: '0 10px 25px -5px rgba(0,0,0,0.1)',
                      border: '1px solid #fed7aa',
                      fontSize: '12px',
                      fontWeight: 'bold'
                    }}
                    formatter={(value) => [`${value} papayas`, 'Count']}
                  />
                </PieChart>
              </ResponsiveContainer>
            )}
          </div>

          <div className="grid grid-cols-3 gap-2 pt-4 border-t border-orange-100 text-center">
            {['Ripen', 'Unripen', 'Defective'].map(name => (
              <div key={name} className="space-y-0.5">
                <div className="flex items-center justify-center gap-1.5 text-[11px] font-bold text-slate-700">
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: COLORS[name] }}></span>
                  <span>{name}</span>
                </div>
                <p className="text-xs font-black text-slate-900">
                  {defaultStats[name.toLowerCase()]}
                </p>
              </div>
            ))}
          </div>
        </div>

        {/* Bar Chart */}
        <div className="glass-card p-6 lg:col-span-2 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-2">
              <h2 className="text-base font-extrabold text-slate-800">Batch Inspection Volumes</h2>
              <span className="text-[10px] font-bold bg-orange-100 text-orange-900 border border-orange-200 px-2 py-0.5 rounded">
                PapayaVision Verified
              </span>
            </div>
            <p className="text-xs text-slate-500 mb-4">Total papaya unit counts categorized by ripeness and defect grade</p>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#fed7aa" strokeOpacity={0.4} />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fontSize: 12, fill: '#78350f', fontWeight: 600 }} />
                <YAxis axisLine={false} tickLine={false} tick={{ fontSize: 11, fill: '#94a3b8' }} />
                <Tooltip 
                  cursor={{ fill: '#fff7ed' }}
                  contentStyle={{ 
                    borderRadius: '12px', 
                    backgroundColor: 'rgba(255, 255, 255, 0.95)',
                    boxShadow: '0 10px 25px -5px rgba(0,0,0,0.1)',
                    border: '1px solid #fed7aa',
                    fontSize: '12px',
                    fontWeight: 'bold'
                  }}
                />
                <Bar dataKey="count" radius={[8, 8, 0, 0]} barSize={42}>
                  {barData.map((entry, index) => (
                    <Cell key={`bar-${index}`} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="pt-3 border-t border-orange-100 flex items-center justify-between text-xs text-slate-600">
            <span>Best held-out model: {bestModelName}</span>
            <span className="text-orange-700 font-bold">Papaya Detection Ready</span>
          </div>
        </div>

        {/* Recent Inspection Feed */}
        <div className="glass-card lg:col-span-3 overflow-hidden">
          <div className="p-6 border-b border-orange-100 flex justify-between items-center bg-orange-50/40">
            <div>
              <h2 className="text-base font-extrabold text-slate-800">Recent Papaya Inspections</h2>
              <p className="text-xs text-slate-500">Live feed of automated papaya classifications</p>
            </div>
            <Link to="/history" className="text-xs font-bold text-orange-700 hover:text-orange-800 flex items-center gap-1">
              View All History <ChevronRight size={14} />
            </Link>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left text-slate-600">
              <thead className="bg-orange-50/60 text-[11px] font-bold text-orange-900/60 uppercase tracking-wider border-b border-orange-100">
                <tr>
                  <th className="px-6 py-3.5">Papaya Sample</th>
                  <th className="px-6 py-3.5">Predicted Grade</th>
                  <th className="px-6 py-3.5">Confidence</th>
                  <th className="px-6 py-3.5">Morphology Scores</th>
                  <th className="px-6 py-3.5">Date &amp; Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-orange-100/60">
                {recent.length === 0 ? (
                  <tr>
                    <td colSpan="5" className="px-6 py-10 text-center text-slate-400 font-semibold">
                      No papaya classifications recorded yet. Click &quot;Detect &amp; Grade Papaya&quot; to test your first sample!
                    </td>
                  </tr>
                ) : (
                  recent.map((item) => (
                    <tr key={item.id} className="hover:bg-orange-50/50 transition-colors">
                      <td className="px-6 py-3.5 font-bold text-slate-800 max-w-[180px] truncate">
                        {item.image_filename}
                      </td>
                      <td className="px-6 py-3.5">
                        <span className={`stat-badge ${
                          item.predicted_class === 'Unripen' ? 'bg-emerald-100 text-emerald-800 border border-emerald-200' :
                          item.predicted_class === 'Ripen' ? 'bg-amber-100 text-amber-800 border border-amber-200' :
                          'bg-rose-100 text-rose-800 border border-rose-200'
                        }`}>
                          <span className={`w-1.5 h-1.5 rounded-full ${
                            item.predicted_class === 'Unripen' ? 'bg-emerald-500' :
                            item.predicted_class === 'Ripen' ? 'bg-amber-500' :
                            'bg-rose-500'
                          }`}></span>
                          {item.predicted_class}
                        </span>
                      </td>
                      <td className="px-6 py-3.5 font-extrabold text-slate-800">
                        {(item.confidence_score * 100).toFixed(1)}%
                      </td>
                      <td className="px-6 py-3.5 text-[11px] text-slate-600">
                        <span className="font-semibold text-slate-800">C:</span> {(item.color_score * 100).toFixed(0)}% • 
                        <span className="font-semibold text-slate-800 ml-1">T:</span> {(item.texture_score * 100).toFixed(0)}% • 
                        <span className="font-semibold text-slate-800 ml-1">S:</span> {(item.shape_score * 100).toFixed(0)}%
                      </td>
                      <td className="px-6 py-3.5 text-slate-500 font-medium">
                        {new Date(item.created_at).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' })}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

      </div>
    </div>
  );
}

function KpiCard({ title, value, subtitle, icon, color, badge, badgeColor }) {
  return (
    <div className="glass-card p-5 space-y-3 relative overflow-hidden">
      <div className="flex items-center justify-between">
        <div className={`p-2.5 rounded-xl ${color}`}>
          {icon}
        </div>
        {badge && (
          <span className={`text-[10px] font-bold px-2 py-0.5 rounded-md border ${badgeColor || 'bg-orange-50 text-orange-800 border-orange-200'}`}>
            {badge}
          </span>
        )}
      </div>
      <div>
        <p className="text-xs font-bold text-slate-500 uppercase tracking-wider">{title}</p>
        <p className="text-2xl font-black text-slate-900 tracking-tight">{value}</p>
        <p className="text-[11px] font-medium text-slate-500 mt-0.5">{subtitle}</p>
      </div>
    </div>
  );
}
