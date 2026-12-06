import { useState, useEffect } from 'react';
import { 
  Download, Search, Trash2, ChevronLeft, ChevronRight, X, 
  Filter, Calendar, Clock, BarChart2, ShieldCheck, AlertTriangle
} from 'lucide-react';
import clsx from 'clsx';
import api, { ServerUrl } from '../api';

export default function HistoryPage() {
  const [data, setData] = useState([]);
  const [pagination, setPagination] = useState(null);
  const [loading, setLoading] = useState(true);
  
  // Filters
  const [page, setPage] = useState(1);
  const [filterClass, setFilterClass] = useState('All');
  const [searchQuery, setSearchQuery] = useState('');
  const [deletingId, setDeletingId] = useState(null);
  
  // Modal
  const [selectedRow, setSelectedRow] = useState(null);

  const fetchResults = async () => {
    setLoading(true);
    try {
      const res = await api.get(`/results?page=${page}&limit=10&filter_class=${filterClass}`);
      setData(res.data.data);
      setPagination(res.data.pagination);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchResults();
  }, [page, filterClass]);

  const handleDelete = async (e, id) => {
    e.stopPropagation();
    if (!window.confirm("Are you sure you want to delete this inspection record?")) return;
    
    setDeletingId(id);
    try {
      await api.delete(`/results/${id}`);
      fetchResults();
      if (selectedRow?.id === id) setSelectedRow(null);
    } catch (err) {
      console.error(err);
      alert("Failed to delete record.");
    } finally {
      setDeletingId(null);
    }
  };

  const exportCSV = () => {
    if (!data.length) return;
    
    const headers = ['ID', 'Filename', 'Predicted Class', 'Confidence', 'Texture', 'Color', 'Shape', 'Processing Time (ms)', 'Date'];
    const csvContent = [
      headers.join(','),
      ...data.map(r => [
        r.id,
        `"${r.image_filename}"`,
        r.predicted_class,
        r.confidence_score.toFixed(4),
        r.texture_score.toFixed(4),
        r.color_score.toFixed(4),
        r.shape_score.toFixed(4),
        r.processing_time_ms,
        `"${new Date(r.created_at).toISOString()}"`
      ].join(','))
    ].join('\n');

    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.setAttribute('download', `papayavision_inspections_${new Date().toISOString().slice(0, 10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const filteredData = data.filter(row => {
    if (!searchQuery) return true;
    return row.image_filename.toLowerCase().includes(searchQuery.toLowerCase()) ||
           row.id.toLowerCase().includes(searchQuery.toLowerCase());
  });

  return (
    <div className="space-y-6">
      {/* Header Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl md:text-3xl font-black text-slate-800 tracking-tight">
            Papaya Inspection History &amp; Detection Logs
          </h1>
          <p className="text-xs md:text-sm text-slate-500 font-medium">
            Audit trail of all automated visual papaya ripeness classifications and morphological defect metrics.
          </p>
        </div>

        <div className="flex items-center gap-3 flex-wrap">
          <div className="relative">
            <Search size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
            <input 
              type="text" 
              placeholder="Search filename..." 
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="bg-white pl-9 pr-3 py-2 text-xs font-semibold rounded-xl border border-orange-200 focus:outline-none focus:ring-2 focus:ring-orange-500/30 focus:border-orange-500 shadow-sm w-44 sm:w-56"
            />
          </div>

          <div className="flex items-center gap-1.5 bg-white border border-orange-200 rounded-xl px-2.5 py-1.5 shadow-sm">
            <Filter size={14} className="text-orange-400" />
            <select 
              value={filterClass}
              onChange={(e) => { setFilterClass(e.target.value); setPage(1); }}
              className="bg-transparent text-xs font-bold text-slate-700 focus:outline-none cursor-pointer"
            >
              <option value="All">All Grades</option>
              <option value="Ripen">Ripen</option>
              <option value="Unripen">Unripen</option>
              <option value="Defective">Defective</option>
            </select>
          </div>

          <button 
            onClick={exportCSV} 
            className="btn-secondary text-xs font-bold h-9 px-3.5" 
            disabled={data.length === 0}
          >
            <Download size={14} /> Export CSV
          </button>
        </div>
      </div>

      {/* Main Table Card */}
      <div className="glass-card overflow-hidden">
        <div className="overflow-x-auto min-h-[420px]">
          {loading ? (
            <div className="flex flex-col items-center justify-center py-28 space-y-3">
              <div className="animate-spin rounded-full h-10 w-10 border-4 border-orange-200 border-t-orange-600"></div>
              <p className="text-xs font-bold text-slate-400 uppercase tracking-wider">Retrieving Inspection Database...</p>
            </div>
          ) : (
            <table className="w-full text-xs text-left text-slate-600">
              <thead className="text-[11px] font-bold text-slate-400 uppercase tracking-wider bg-orange-50/60 border-b border-orange-100">
                <tr>
                  <th className="px-6 py-4">Papaya Sample</th>
                  <th className="px-6 py-4">Grade &amp; Class</th>
                  <th className="px-6 py-4">Confidence</th>
                  <th className="px-6 py-4">Morphology (Color / Texture / Shape)</th>
                  <th className="px-6 py-4">Timestamp</th>
                  <th className="px-6 py-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredData.length === 0 ? (
                  <tr>
                    <td colSpan="6" className="px-6 py-14 text-center text-slate-400 font-semibold">
                      No inspection records match the current filter.
                    </td>
                  </tr>
                ) : (
                  filteredData.map((row) => (
                    <tr 
                      key={row.id} 
                      className="hover:bg-slate-50/80 transition-colors cursor-pointer group"
                      onClick={() => setSelectedRow(row)}
                    >
                      <td className="px-6 py-3.5 font-bold text-slate-900 flex items-center gap-3">
                        <div className="w-11 h-11 rounded-xl overflow-hidden bg-slate-100 border border-slate-200 shrink-0 shadow-sm relative">
                          <img 
                            src={ServerUrl + row.image_url} 
                            alt={row.image_filename} 
                            className="w-full h-full object-cover group-hover:scale-110 transition-transform duration-200" 
                            onError={(e) => {
                              e.target.style.display = 'none';
                            }}
                          />
                        </div>
                        <div className="min-w-0">
                          <p className="truncate max-w-[160px] font-extrabold text-slate-800" title={row.image_filename}>
                            {row.image_filename}
                          </p>
                          <p className="text-[10px] font-mono text-slate-400 truncate">ID: {row.id.split('-')[0]}</p>
                        </div>
                      </td>

                      <td className="px-6 py-3.5">
                        <span className={clsx(
                          "stat-badge shadow-sm",
                          row.predicted_class === 'Unripen' ? 'bg-emerald-100 text-emerald-800 border border-emerald-200' :
                          row.predicted_class === 'Ripen' ? 'bg-amber-100 text-amber-800 border border-amber-200' :
                          'bg-rose-100 text-rose-800 border border-rose-200'
                        )}>
                          <span className={clsx(
                            "w-1.5 h-1.5 rounded-full",
                            row.predicted_class === 'Unripen' ? 'bg-emerald-600' :
                            row.predicted_class === 'Ripen' ? 'bg-amber-600' :
                            'bg-rose-600'
                          )}></span>
                          {row.predicted_class}
                        </span>
                      </td>

                      <td className="px-6 py-3.5 font-extrabold text-slate-800">
                        <div className="flex items-center gap-2">
                          <div className="w-16 h-1.5 bg-slate-200 rounded-full overflow-hidden">
                            <div 
                              className={clsx(
                                "h-full rounded-full",
                                row.predicted_class === 'Unripen' ? 'bg-emerald-500' :
                                row.predicted_class === 'Ripen' ? 'bg-amber-500' :
                                'bg-rose-500'
                              )}
                              style={{ width: `${row.confidence_score * 100}%` }}
                            ></div>
                          </div>
                          <span>{(row.confidence_score * 100).toFixed(1)}%</span>
                        </div>
                      </td>

                      <td className="px-6 py-3.5 text-[11px] text-slate-500">
                        <span className="font-semibold text-slate-700">C:</span> {(row.color_score * 100).toFixed(0)}% • 
                        <span className="font-semibold text-slate-700 ml-1">T:</span> {(row.texture_score * 100).toFixed(0)}% • 
                        <span className="font-semibold text-slate-700 ml-1">S:</span> {(row.shape_score * 100).toFixed(0)}%
                      </td>

                      <td className="px-6 py-3.5 text-slate-400 font-medium whitespace-nowrap">
                        {new Date(row.created_at).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' })}
                      </td>

                      <td className="px-6 py-3.5 text-right">
                        <button 
                          onClick={(e) => handleDelete(e, row.id)}
                          disabled={deletingId === row.id}
                          className="p-1.5 text-slate-400 hover:text-rose-600 hover:bg-rose-50 rounded-lg transition-colors disabled:opacity-50"
                          title="Delete Record"
                        >
                          <Trash2 size={16} />
                        </button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          )}
        </div>

        {/* Pagination Footer */}
        {!loading && pagination && pagination.total_pages > 1 && (
          <div className="px-6 py-3.5 border-t border-slate-200 bg-slate-50/60 flex items-center justify-between text-xs">
            <span className="text-slate-500">
              Showing <span className="font-bold text-slate-800">{((pagination.current_page - 1) * pagination.items_per_page) + 1}</span> to <span className="font-bold text-slate-800">{Math.min(pagination.current_page * pagination.items_per_page, pagination.total_items)}</span> of <span className="font-bold text-slate-800">{pagination.total_items}</span> Inspections
            </span>
            <div className="flex gap-2">
              <button 
                onClick={() => setPage(page - 1)} 
                disabled={page === 1}
                className="p-1.5 rounded-lg border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 disabled:opacity-40"
              >
                <ChevronLeft size={16} />
              </button>
              <button 
                onClick={() => setPage(page + 1)} 
                disabled={page === pagination.total_pages}
                className="p-1.5 rounded-lg border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 disabled:opacity-40"
              >
                <ChevronRight size={16} />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Detail Modal */}
      {selectedRow && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/60 backdrop-blur-sm animate-in fade-in duration-200">
          <div className="bg-white rounded-3xl max-w-2xl w-full shadow-2xl flex flex-col md:flex-row overflow-hidden animate-in zoom-in-95 duration-200 border border-slate-200">
            {/* Image Side */}
            <div className="w-full md:w-1/2 bg-slate-900 flex items-center justify-center relative min-h-[300px] p-4">
              <img 
                src={ServerUrl + selectedRow.image_url} 
                alt="Papaya Sample" 
                className="max-h-full max-w-full object-contain rounded-xl shadow-md" 
              />
              <div className="absolute top-3 left-3 px-2.5 py-1 rounded-md bg-black/60 backdrop-blur-md text-white text-[10px] font-mono">
                {selectedRow.image_filename}
              </div>
            </div>
            
            {/* Details Side */}
            <div className="w-full md:w-1/2 p-6 flex flex-col relative justify-between">
              <button 
                onClick={() => setSelectedRow(null)}
                className="absolute top-4 right-4 p-1.5 rounded-xl text-slate-400 hover:bg-slate-100 hover:text-slate-700 transition-colors"
              >
                <X size={18} />
              </button>

              <div className="space-y-4">
                <div>
                  <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">
                    Inspection Result
                  </div>
                  <div className="flex items-center gap-2">
                    <span className={clsx(
                      "px-3 py-1 rounded-xl text-sm font-extrabold shadow-sm",
                      selectedRow.predicted_class === 'Unripen' ? 'bg-emerald-100 text-emerald-800' :
                      selectedRow.predicted_class === 'Ripen' ? 'bg-amber-100 text-amber-800' :
                      'bg-rose-100 text-rose-800'
                    )}>
                      {selectedRow.predicted_class}
                    </span>
                    <span className="text-xs font-bold text-slate-500">
                      {(selectedRow.confidence_score * 100).toFixed(1)}% Confidence
                    </span>
                  </div>
                </div>

                <div className="space-y-2 pt-2">
                  <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider">
                    Morphological Metrics
                  </div>
                  <div className="grid grid-cols-3 gap-2">
                    <div className="bg-slate-50 p-2.5 rounded-xl border border-slate-200/80 text-center">
                      <p className="text-[10px] text-slate-400 uppercase font-bold">Color</p>
                      <p className="text-sm font-extrabold text-slate-800">{(selectedRow.color_score * 100).toFixed(0)}%</p>
                    </div>
                    <div className="bg-slate-50 p-2.5 rounded-xl border border-slate-200/80 text-center">
                      <p className="text-[10px] text-slate-400 uppercase font-bold">Texture</p>
                      <p className="text-sm font-extrabold text-slate-800">{(selectedRow.texture_score * 100).toFixed(0)}%</p>
                    </div>
                    <div className="bg-slate-50 p-2.5 rounded-xl border border-slate-200/80 text-center">
                      <p className="text-[10px] text-slate-400 uppercase font-bold">Shape</p>
                      <p className="text-sm font-extrabold text-slate-800">{(selectedRow.shape_score * 100).toFixed(0)}%</p>
                    </div>
                  </div>
                </div>

                <div className="p-3 rounded-xl bg-slate-50 border border-slate-200/80 text-xs space-y-1">
                  <p className="font-bold text-slate-700">Classification Assessment:</p>
                  <p className="text-slate-500 text-[11px] leading-relaxed">
                    {selectedRow.predicted_class === 'Unripen' && 'The model classified this papaya as unripen.'}
                    {selectedRow.predicted_class === 'Ripen' && 'The model classified this papaya as ripen.'}
                    {selectedRow.predicted_class === 'Defective' && 'The model classified this papaya as defective.'}
                  </p>
                </div>
              </div>

              <div className="text-[11px] text-slate-400 pt-4 border-t border-slate-100 flex items-center justify-between">
                <span>{new Date(selectedRow.created_at).toLocaleString()}</span>
                <span>Latency: {selectedRow.processing_time_ms}ms</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
