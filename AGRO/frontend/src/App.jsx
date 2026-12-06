import { BrowserRouter as Router, Routes, Route, NavLink } from 'react-router-dom';
import { LayoutDashboard, Camera, History, Info, Menu, ShieldCheck, Sparkles, Activity, GitCompare } from 'lucide-react';
import { useState } from 'react';
import Dashboard from './pages/Dashboard';
import Classify from './pages/Classify';
import HistoryPage from './pages/HistoryPage';
import About from './pages/About';
import ModelComparison from './pages/ModelComparison';

// Custom Papaya Icon Component for the Brand
function PapayaBrandIcon() {
  return (
    <svg className="w-6 h-6" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M40 8 C48 4, 56 10, 52 18 C46 16, 42 12, 40 8 Z" fill="#2d6a4f"/>
      <path d="M32 6 C20 6, 12 18, 12 34 C12 48, 20 58, 32 58 C44 58, 52 48, 52 34 C52 18, 44 6, 32 6 Z" fill="#40916c"/>
      <path d="M32 9 C22 9, 15 20, 15 34 C15 46, 22 55, 32 55 C42 55, 49 46, 49 34 C49 20, 42 9, 32 9 Z" fill="#fed7aa"/>
      <path d="M32 11 C24 11, 17 21, 17 34 C17 45, 23 53, 32 53 C41 53, 47 45, 47 34 C47 21, 40 11, 32 11 Z" fill="#ea580c"/>
      <ellipse cx="32" cy="34" rx="6.5" ry="14" fill="#991b1b"/>
      <circle cx="32" cy="25" r="1.5" fill="#18181b"/>
      <circle cx="30" cy="29" r="1.5" fill="#18181b"/>
      <circle cx="34" cy="30" r="1.5" fill="#18181b"/>
      <circle cx="31.5" cy="34" r="1.6" fill="#18181b"/>
      <circle cx="33.5" cy="38" r="1.5" fill="#18181b"/>
      <circle cx="30" cy="41" r="1.4" fill="#18181b"/>
    </svg>
  );
}

function App() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const navItems = [
    { path: '/', icon: <LayoutDashboard size={19} />, label: 'Dashboard', badge: 'Live' },
    { path: '/classify', icon: <Camera size={19} />, label: 'Detect Papaya', highlight: true },
    { path: '/compare', icon: <GitCompare size={19} />, label: 'Model Metrics', badge: 'New' },
    { path: '/history', icon: <History size={19} />, label: 'History Logs' },
    { path: '/about', icon: <Info size={19} />, label: 'Model & Architecture' },
  ];

  return (
    <Router>
      <div className="flex h-screen papaya-bg-container text-slate-800 overflow-hidden font-sans relative">
        {/* Layered Watermark and Ambient Floating Glow Orbs */}
        <div className="papaya-watermark-overlay"></div>
        <div className="ambient-orb-papaya"></div>
        <div className="ambient-orb-leaf"></div>

        {/* Sidebar with Frosted Glassmorphism */}
        <aside className="w-64 bg-white/85 backdrop-blur-2xl border-r border-orange-200/60 hidden md:flex flex-col z-20 shadow-xl shadow-orange-950/5">
          <div className="p-6 border-b border-orange-100/80 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="w-11 h-11 rounded-2xl bg-gradient-to-tr from-orange-600 via-amber-500 to-emerald-600 p-0.5 flex items-center justify-center shadow-lg shadow-orange-600/25">
                <div className="w-full h-full bg-white/95 rounded-[14px] flex items-center justify-center">
                  <PapayaBrandIcon />
                </div>
              </div>
              <div>
                <h1 className="text-xl font-black tracking-tight bg-gradient-to-r from-orange-600 via-amber-600 to-emerald-700 bg-clip-text text-transparent">
                  PapayaVision
                </h1>
                <p className="text-[11px] font-bold text-orange-600 uppercase tracking-wider">Papaya AI Detector</p>
              </div>
            </div>
          </div>
          
          <div className="px-4 py-3">
            <div className="px-3 py-2 rounded-xl bg-gradient-to-r from-orange-50 to-amber-50/80 border border-orange-200/70 flex items-center justify-between shadow-sm">
              <div className="flex items-center gap-2 text-xs font-bold text-orange-950 truncate">
                <span className="w-2.5 h-2.5 rounded-full bg-orange-500 animate-pulse shrink-0"></span>
                <span className="truncate">EfficientNet + MobileNet + baseline CNN</span>
              </div>
              <span className="text-[10px] font-extrabold bg-orange-200/80 text-orange-900 px-1.5 py-0.5 rounded shrink-0">3 Classes</span>
            </div>
          </div>

          <nav className="flex-1 px-3 py-2 space-y-1.5 overflow-y-auto custom-scrollbar">
            <div className="px-3 py-1.5 text-[10px] font-bold text-orange-900/40 uppercase tracking-wider">Navigation</div>
            {navItems.map((item) => (
              <NavLink
                key={item.path}
                to={item.path}
                className={({ isActive }) =>
                  `flex items-center justify-between px-3.5 py-2.5 rounded-xl transition-all duration-200 text-sm font-bold group ${
                    isActive
                      ? 'bg-gradient-to-r from-orange-600 via-papaya-500 to-amber-600 text-white shadow-md shadow-orange-600/25'
                      : 'text-slate-600 hover:bg-orange-50/80 hover:text-orange-900'
                  }`
                }
              >
                {({ isActive }) => (
                  <>
                    <div className="flex items-center gap-3">
                      <span className={isActive ? 'text-white' : 'text-orange-400 group-hover:text-orange-600'}>
                        {item.icon}
                      </span>
                      <span>{item.label}</span>
                    </div>
                    {item.badge && (
                      <span className={`text-[10px] font-bold px-1.5 py-0.5 rounded-full ${
                        isActive ? 'bg-white/20 text-white' : 'bg-orange-100 text-orange-800'
                      }`}>
                        {item.badge}
                      </span>
                    )}
                    {item.highlight && !isActive && (
                      <span className="w-2 h-2 rounded-full bg-orange-500 animate-ping"></span>
                    )}
                  </>
                )}
              </NavLink>
            ))}
          </nav>
          
          <div className="p-4 border-t border-orange-100/80 bg-orange-50/40">
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-lg bg-orange-100 text-orange-900 flex items-center justify-center font-bold text-xs border border-orange-200">
                AI
              </div>
              <div className="flex-1 min-w-0">
                <p className="text-xs font-bold text-slate-800 truncate">RNSIT Dept of ISE</p>
                <p className="text-[10px] font-semibold text-orange-700/80 truncate">Batch 2026 • PapayaVision AI</p>
              </div>
            </div>
          </div>
        </aside>

        {/* Main Content Area */}
        <div className="flex-1 flex flex-col h-screen overflow-hidden relative z-10">
          {/* Top Frosted Navbar */}
          <header className="bg-white/80 backdrop-blur-xl border-b border-orange-200/50 h-16 flex items-center justify-between px-6 shrink-0 shadow-sm z-10">
            <div className="flex items-center gap-3">
              <button 
                className="md:hidden p-2 rounded-lg text-slate-600 hover:bg-orange-50 hover:text-orange-800 transition-colors"
                onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
                aria-label="Toggle Menu"
              >
                <Menu size={22} />
              </button>
              <div className="flex items-center gap-2 md:hidden">
                <PapayaBrandIcon />
                <span className="font-extrabold text-lg text-orange-700">PapayaVision</span>
              </div>
              <div className="hidden md:flex items-center gap-2 text-xs font-medium text-slate-600">
                <span className="font-bold text-orange-950">PapayaVision AI</span>
                <span className="text-orange-300">•</span>
                <span>Automated Papaya Ripeness & Defect Detection System</span>
                <span className="text-orange-300">•</span>
                <span className="text-emerald-700 font-semibold flex items-center gap-1">
                  <ShieldCheck size={14} /> Comparing EfficientNetV2-B2, MobileNetV2, and baseline CNN
                </span>
              </div>
            </div>
            
            <div className="flex items-center gap-3">
              <div className="text-xs font-semibold text-orange-900 bg-orange-50/90 border border-orange-200 px-3 py-1.5 rounded-full flex items-center gap-2 shadow-sm">
                <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
                <span>{new Date().toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' })}</span>
              </div>
            </div>
          </header>

          {/* Mobile Menu Overlay */}
          {mobileMenuOpen && (
            <div className="md:hidden fixed inset-0 z-50 flex animate-in fade-in duration-200">
              <div className="w-64 bg-white/95 backdrop-blur-2xl shadow-2xl h-full flex flex-col border-r border-orange-200">
                <div className="p-6 border-b border-orange-100 flex justify-between items-center">
                  <div className="flex items-center gap-2.5">
                    <PapayaBrandIcon />
                    <h1 className="text-xl font-bold text-orange-800">PapayaVision</h1>
                  </div>
                  <button onClick={() => setMobileMenuOpen(false)} className="text-slate-400 hover:text-slate-600 text-2xl">&times;</button>
                </div>
                <nav className="flex-1 p-4 space-y-1.5">
                  {navItems.map((item) => (
                    <NavLink
                      key={item.path}
                      to={item.path}
                      onClick={() => setMobileMenuOpen(false)}
                      className={({ isActive }) =>
                        `flex items-center gap-3 px-4 py-3 rounded-xl transition-all text-sm font-semibold ${
                          isActive
                            ? 'bg-gradient-to-r from-orange-600 to-amber-600 text-white shadow-md'
                            : 'text-slate-700 hover:bg-orange-50'
                        }`
                      }
                    >
                      {item.icon}
                      {item.label}
                    </NavLink>
                  ))}
                </nav>
              </div>
              <div className="flex-1 bg-black/40 backdrop-blur-sm" onClick={() => setMobileMenuOpen(false)}></div>
            </div>
          )}

          {/* Page Body with Custom Scrollbar */}
          <main className="flex-1 overflow-auto p-4 md:p-8 custom-scrollbar">
            <div className="max-w-7xl mx-auto w-full">
              <Routes>
                <Route path="/" element={<Dashboard />} />
                <Route path="/classify" element={<Classify />} />
                <Route path="/compare" element={<ModelComparison />} />
                <Route path="/history" element={<HistoryPage />} />
                <Route path="/about" element={<About />} />
              </Routes>
            </div>
          </main>
        </div>
      </div>
    </Router>
  );
}

export default App;
