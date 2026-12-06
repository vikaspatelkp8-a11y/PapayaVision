import { 
  BookOpen, Users, GitMerge, FileText, Cpu, CheckCircle2, 
  Layers, ShieldCheck, Sparkles, Award, ArrowRight
} from 'lucide-react';

export default function About() {
  return (
    <div className="max-w-5xl mx-auto space-y-10 pb-8">
      
      {/* Hero Header */}
      <div className="text-center space-y-3">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-orange-100 border border-orange-200 text-orange-900 text-xs font-bold uppercase tracking-wider">
          <Sparkles size={14} className="text-orange-600" />
          RNSIT Dept. of Information Science &amp; Engineering
        </div>
        <h1 className="text-4xl md:text-5xl font-black tracking-tight logo-gradient">
          PapayaVision AI Architecture
        </h1>
        <p className="text-base md:text-lg text-slate-600 max-w-2xl mx-auto font-medium leading-relaxed">
          EfficientNetV2-B2, MobileNetV2, and a baseline CNN classify papaya as ripen, unripen, or defective (<em>Carica papaya</em>).
        </p>
      </div>

      {/* Project Objectives */}
      <section className="glass-card p-8 space-y-6">
        <div className="flex items-center justify-between border-b border-orange-100 pb-4">
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-orange-100 text-orange-800">
              <BookOpen size={22} />
            </div>
            <div>
              <h2 className="text-xl font-extrabold text-slate-800">Research Objectives</h2>
              <p className="text-xs text-slate-400">Core pillars guiding our visual papaya inspection methodology</p>
            </div>
          </div>
          <span className="text-xs font-bold px-2.5 py-1 rounded-full bg-orange-50 text-orange-700 border border-orange-200">
            Phase 1
          </span>
        </div>

        <div className="grid md:grid-cols-2 gap-4">
          <ObjectiveCard 
            title="Automated Papaya Ripeness Grading" 
            desc="Classifies papaya images into the three dataset categories: Ripen, Unripen, and Defective."
          />
          <ObjectiveCard 
            title="Supplementary Visual Features" 
            desc="Reports handcrafted descriptors such as HSV color ratios, lesion-related masks, and surface texture alongside the model classification."
          />
          <ObjectiveCard 
            title="Real-Time Edge Inference" 
            desc="Compares two ImageNet-pretrained networks with a baseline CNN trained from scratch."
          />
          <ObjectiveCard 
            title="Defective Fruit Classification" 
            desc="Highlights defective fruit in the image-level classification dataset."
          />
        </div>
      </section>

      {/* Methodology Pipeline */}
      <section className="glass-card p-8 space-y-6">
        <div className="flex items-center gap-3 border-b border-slate-100 pb-4">
          <div className="p-2.5 rounded-xl bg-teal-100 text-teal-800">
            <GitMerge size={22} />
          </div>
          <div>
            <h2 className="text-xl font-extrabold text-slate-800">End-to-End Processing Pipeline</h2>
            <p className="text-xs text-slate-400">Sequential stages from sensory acquisition to quality categorization</p>
          </div>
        </div>
        
        <div className="grid grid-cols-1 md:grid-cols-5 gap-3 py-4 relative">
          <FlowStep 
            number="01" 
            title="Image Acquisition" 
            desc="High-resolution harvest imaging under variable illumination" 
          />
          <FlowStep 
            number="02" 
            title="Botanical Filter" 
            desc="Foregound segmentation & scene validation" 
          />
          <FlowStep 
            number="03" 
            title="Handcrafted CV" 
            desc="HSV colorimetry, necrosis mask, & texture variance" 
          />
          <FlowStep 
            number="04" 
            title="EfficientNetV2-B2, MobileNetV2, and Baseline CNN"
            desc="Three classifiers evaluated on the same held-out papaya image split"
          />
          <FlowStep 
            number="05" 
            title="Classification Output" 
            desc="Image classification (Ripen / Unripen / Defective)" 
          />
        </div>
      </section>

      {/* Literature Review */}
      <section className="glass-card p-0 overflow-hidden">
        <div className="p-6 border-b border-slate-100 bg-slate-50/60 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-emerald-100 text-emerald-800">
              <FileText size={20} />
            </div>
            <div>
              <h2 className="text-lg font-extrabold text-slate-800">Literature Survey</h2>
              <p className="text-xs text-slate-400">Comparative evaluation of preceding agricultural classification works</p>
            </div>
          </div>
          <span className="text-[11px] font-bold text-slate-500 bg-white border border-slate-200 px-3 py-1 rounded-lg">
            5 Key References
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-400 uppercase text-[10px] font-bold tracking-wider border-b border-slate-100">
              <tr>
                <th className="px-6 py-3.5">Ref</th>
                <th className="px-6 py-3.5">Authors & Year</th>
                <th className="px-6 py-3.5">Methodology</th>
                <th className="px-6 py-3.5">Key Findings & Limitations</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-slate-600">
              <SurveyRow 
                refNum="[1]" 
                author="Smith et al., 2021" 
                tech="Traditional ML, SVM, Color Histograms" 
                findings="Achieved good accuracy under controlled studio lighting; lacked robustness against ambient agricultural shadows."
              />
              <SurveyRow 
                refNum="[2]" 
                author="Chen et al., 2020" 
                tech="GLCM Texture Analysis + Random Forest" 
                findings="Effective for detecting surface lesions, but showed difficulty in distinguishing transitional ripening stages."
              />
              <SurveyRow 
                refNum="[3]" 
                author="Patel & Desai, 2023" 
                tech="MobileNetV2 Transfer Learning" 
                findings="Validated MobileNet lightweight efficiency with sub-100ms inference times on embedded edge devices."
              />
              <SurveyRow 
                refNum="[4]" 
                author="Wang & Liu, 2022" 
                tech="Hybrid Feature Fusion (CNN + Handcrafted)" 
                findings="Proved that fusing explicit colorimetry with deep representations drastically outperforms standalone CNNs."
              />
              <SurveyRow 
                refNum="[5]" 
                author="Tan & Le, 2021" 
                tech="EfficientNetV2 Progressive Learning" 
                findings="Fused-MBConv layers and Squeeze-and-Excitation attention accelerate convergence while improving multi-class lesion separation."
              />
            </tbody>
          </table>
        </div>
      </section>

      {/* Project Team */}
      <section className="glass-card p-8 bg-gradient-to-br from-slate-900 via-emerald-950 to-slate-950 text-white border-0 shadow-xl space-y-8">
        <div className="text-center space-y-2">
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-emerald-500/20 border border-emerald-400/30 text-emerald-300 text-xs font-bold uppercase tracking-wider">
            <Award size={14} /> Academic Project Team
          </div>
          <h2 className="text-2xl md:text-3xl font-extrabold tracking-tight">
            RNS Institute of Technology
          </h2>
          <p className="text-xs md:text-sm text-emerald-200/70 max-w-md mx-auto">
            Department of Information Science and Engineering • Bengaluru, India
          </p>
        </div>
        
        {/* Project Guide Card */}
        <div className="max-w-md mx-auto text-center p-5 rounded-2xl bg-white/10 border border-white/15 backdrop-blur-md shadow-lg">
          <p className="text-[10px] text-emerald-400 uppercase tracking-widest font-extrabold mb-1">Project Guide</p>
          <h3 className="text-xl font-extrabold">Divyashree S</h3>
          <p className="text-xs text-emerald-200/80 font-medium mt-0.5">Assistant Professor, Dept. of ISE</p>
        </div>

        {/* Student Contributors */}
        <div>
          <p className="text-[10px] text-center text-slate-400 uppercase tracking-widest font-extrabold mb-4">
            Student Researchers
          </p>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <TeamMember name="Siddling" usn="1RN23IS201" />
            <TeamMember name="Teju R S" usn="1RN23IS219" />
            <TeamMember name="Veeresh" usn="1RN23IS238" />
            <TeamMember name="Vikas Patel KP" usn="1RN23IS242" />
          </div>
        </div>
      </section>

    </div>
  );
}

function ObjectiveCard({ title, desc }) {
  return (
    <div className="p-4 rounded-xl bg-slate-50/80 border border-slate-200/70 hover:border-emerald-500/30 hover:bg-emerald-50/20 transition-all duration-200 space-y-1.5">
      <h3 className="font-extrabold text-slate-800 text-sm">{title}</h3>
      <p className="text-slate-500 text-xs leading-relaxed">{desc}</p>
    </div>
  );
}

function FlowStep({ number, title, desc }) {
  return (
    <div className="p-4 rounded-2xl bg-slate-50/90 border border-slate-200/80 flex flex-col justify-between text-center space-y-2 group hover:border-emerald-500 hover:shadow-sm transition-all duration-200">
      <div className="w-9 h-9 rounded-xl bg-emerald-100 text-emerald-800 font-extrabold text-xs flex items-center justify-center mx-auto group-hover:bg-emerald-700 group-hover:text-white transition-colors">
        {number}
      </div>
      <div>
        <h4 className="font-extrabold text-slate-800 text-xs mb-1">{title}</h4>
        <p className="text-[10px] text-slate-500 leading-relaxed">{desc}</p>
      </div>
    </div>
  );
}

function SurveyRow({ refNum, author, tech, findings }) {
  return (
    <tr className="hover:bg-slate-50/80 transition-colors">
      <td className="px-6 py-3.5 font-bold text-slate-900">{refNum}</td>
      <td className="px-6 py-3.5 text-slate-800 font-bold">{author}</td>
      <td className="px-6 py-3.5">
        <span className="inline-block bg-emerald-50 text-emerald-800 px-2 py-0.5 rounded text-[11px] font-semibold border border-emerald-200/60">
          {tech}
        </span>
      </td>
      <td className="px-6 py-3.5 text-slate-600 leading-relaxed">{findings}</td>
    </tr>
  );
}

function TeamMember({ name, usn }) {
  return (
    <div className="bg-white/5 border border-white/10 hover:border-emerald-400/40 rounded-xl p-3.5 text-center transition-all duration-200 hover:-translate-y-0.5">
      <h4 className="font-extrabold text-sm">{name}</h4>
      <p className="text-[10px] text-emerald-300 font-mono mt-0.5">{usn}</p>
    </div>
  );
}
