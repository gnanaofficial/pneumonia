import type { ApiResponse } from '../types';
import { ArrowLeft, CheckCircle2, AlertTriangle, Info, Download, Mail, Loader2, Send, Activity } from 'lucide-react';
import { useState, useRef } from 'react';
import html2canvas from 'html2canvas';
import { jsPDF } from 'jspdf';

export function ResultsDashboard({ data, xrayUrl, ctUrl, onReset }: { data: ApiResponse, xrayUrl: string | null, ctUrl: string | null, onReset: () => void }) {
  const { patient_record, heatmap } = data;
  const isPneumonia = patient_record.FinalDiagnosis.includes('PNEUMONIA') || patient_record.FinalDiagnosis.includes('Pneumonia Detected');
  
  const [isExporting, setIsExporting] = useState(false);
  const [showEmailModal, setShowEmailModal] = useState(false);
  const [emailAddress, setEmailAddress] = useState('');
  const [isEmailing, setIsEmailing] = useState(false);
  
  const dashboardRef = useRef<HTMLDivElement>(null);

  const generatePDF = async () => {
    if (!dashboardRef.current) return null;
    try {
      const canvas = await html2canvas(dashboardRef.current, { scale: 2, useCORS: true, logging: true });
      const imgData = canvas.toDataURL('image/jpeg', 1.0);
      const pdf = new jsPDF({
        orientation: 'p',
        unit: 'mm',
        format: 'a4'
      });
      const pdfWidth = pdf.internal.pageSize.getWidth();
      const pdfHeight = (canvas.height * pdfWidth) / canvas.width;
      pdf.addImage(imgData, 'JPEG', 0, 0, pdfWidth, pdfHeight);
      return pdf;
    } catch (err: any) {
      console.error('Failed to generate PDF', err);
      alert('PDF generation failed: ' + (err?.message || String(err)));
      return null;
    }
  };

  const handleDownloadPDF = async () => {
    setIsExporting(true);
    try {
      const pdf = await generatePDF();
      if (pdf) {
        pdf.save(`Pneumonia_Report_${patient_record.Name.replace(/\s+/g, '_')}_${patient_record.PatientID}.pdf`);
      }
    } catch (e: any) {
      alert('Export PDF Error: ' + (e?.message || String(e)));
    }
    setIsExporting(false);
  };

  const handleEmailPDF = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!emailAddress) return;
    
    setIsEmailing(true);
    try {
      const pdf = await generatePDF();
      if (!pdf) throw new Error("PDF generation failed");
      
      const pdfBase64 = pdf.output('datauristring');
      
      const formData = new FormData();
      formData.append('email', emailAddress);
      formData.append('pdf_base64', pdfBase64);
      
      const res = await fetch('http://localhost:8000/api/email', {
        method: 'POST',
        body: formData
      });
      const data = await res.json();
      if (data.success) {
        alert("Email sent successfully!");
        setShowEmailModal(false);
      } else {
        alert(data.detail || "Failed to send email");
      }
    } catch (err) {
      alert("Error sending email");
      console.error(err);
    } finally {
      setIsEmailing(false);
    }
  };

  return (
    <div className="w-full max-w-6xl mx-auto space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-700 pb-12">
      {/* Header Controls */}
      <div className="flex flex-col sm:flex-row items-center justify-between mb-2">
        <button onClick={onReset} className="flex items-center gap-2 text-slate-500 hover:text-blue-600 font-bold transition-colors mb-4 sm:mb-0">
          <ArrowLeft size={20} /> Start New Analysis
        </button>
        
        <div className="flex gap-3">
          <button onClick={() => setShowEmailModal(true)} disabled={isExporting || isEmailing} className="flex items-center gap-2 px-5 py-2.5 bg-white border border-slate-200 hover:bg-slate-50 text-slate-700 rounded-xl font-semibold shadow-sm transition-all disabled:opacity-50">
            <Mail size={18} /> Email Results
          </button>
          <button onClick={handleDownloadPDF} disabled={isExporting} className="flex items-center gap-2 px-5 py-2.5 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-700 hover:to-indigo-700 text-white rounded-xl font-semibold shadow-lg shadow-blue-500/30 transition-all disabled:opacity-50">
            {isExporting ? <Loader2 size={18} className="animate-spin" /> : <Download size={18} />}
            Export PDF
          </button>
        </div>
      </div>

      {showEmailModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/60 backdrop-blur-sm animate-in fade-in duration-200">
          <div className="bg-white rounded-3xl p-8 w-full max-w-md shadow-2xl relative border border-slate-100">
            <h3 className="text-2xl font-bold text-slate-800 mb-2">Email Medical Report</h3>
            <p className="text-slate-500 mb-6">Send the encrypted PDF diagnostic report securely.</p>
            <form onSubmit={handleEmailPDF} className="space-y-5">
              <div>
                <label className="block text-sm font-semibold text-slate-700 mb-1.5">Recipient Address</label>
                <input required type="email" value={emailAddress} onChange={e => setEmailAddress(e.target.value)} className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl outline-none focus:ring-4 focus:ring-blue-500/20 focus:border-blue-500 transition-all text-slate-800" placeholder="doctor@hospital.com" />
              </div>
              <div className="flex gap-3 pt-4">
                <button type="button" onClick={() => setShowEmailModal(false)} className="flex-1 py-3 text-slate-600 hover:bg-slate-100 rounded-xl font-bold transition-colors">Cancel</button>
                <button type="submit" disabled={isEmailing} className="flex-1 flex justify-center items-center gap-2 bg-blue-600 hover:bg-blue-700 text-white py-3 rounded-xl font-bold shadow-lg shadow-blue-500/30 transition-all disabled:opacity-50">
                  {isEmailing ? <Loader2 size={18} className="animate-spin" /> : <Send size={18} />}
                  Send Report
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Main Report to Capture */}
      <div ref={dashboardRef} className="bg-slate-50 p-2 sm:p-4 rounded-3xl border border-slate-100/50">
        
        {/* Top Section: Diagnostics and Patient Info */}
        <div className="grid lg:grid-cols-12 gap-6 mb-6">
          
          {/* Verdict Card */}
          <div className="lg:col-span-7 bg-white rounded-3xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] border border-slate-100 p-8 sm:p-10 relative overflow-hidden group">
            <div className={`absolute top-0 left-0 w-2 h-full ${isPneumonia ? 'bg-red-500' : 'bg-green-500'}`} />
            
            <div className="flex justify-between items-start mb-6">
              <div>
                <h3 className="text-sm font-bold tracking-widest text-slate-400 uppercase mb-2">AI Diagnostic Verdict</h3>
                <div className="flex items-center gap-3">
                  {isPneumonia ? (
                    <AlertTriangle className="text-red-500 shrink-0" size={36} />
                  ) : (
                    <CheckCircle2 className="text-green-500 shrink-0" size={36} />
                  )}
                  <h2 className={`text-4xl sm:text-5xl font-black tracking-tight ${isPneumonia ? 'text-red-600' : 'text-green-600'}`}>
                    {patient_record.FinalDiagnosis}
                  </h2>
                </div>
              </div>
            </div>
            
            <div className="mt-10 p-6 bg-slate-50 rounded-2xl border border-slate-100">
              <div className="flex justify-between items-end mb-3">
                <h4 className="font-bold text-slate-700 flex items-center gap-2">
                  <Activity size={18} className="text-blue-500" /> Ensemble Confidence
                </h4>
                <div className="text-right">
                  <span className="text-3xl font-black text-slate-800">{patient_record.ConfidenceScore}</span>
                </div>
              </div>
              <div className="w-full bg-slate-200/60 rounded-full h-3 overflow-hidden">
                <div 
                  className={`h-full rounded-full transition-all duration-1000 ease-out ${isPneumonia ? 'bg-gradient-to-r from-red-500 to-red-600' : 'bg-gradient-to-r from-green-500 to-green-600'}`}
                  style={{ width: patient_record.ConfidenceScore }}
                />
              </div>
              <p className="text-xs font-medium text-slate-500 mt-4 text-center">
                Averaged output from our Multimodal ResNet, DenseNet, and EfficientNet.
              </p>
            </div>
          </div>

          {/* Patient Card */}
          <div className="lg:col-span-5 bg-gradient-to-br from-slate-800 to-slate-900 rounded-3xl shadow-[0_8px_30px_rgb(0,0,0,0.08)] p-8 sm:p-10 text-white relative overflow-hidden">
            <div className="absolute -right-10 -top-10 text-white/5 rotate-12">
              <Info size={200} />
            </div>
            
            <h3 className="text-lg font-bold text-blue-300 mb-8 flex items-center gap-2 uppercase tracking-wider text-sm">
               Patient Demographics
            </h3>
            
            <div className="grid grid-cols-2 gap-y-8 gap-x-6 relative z-10">
              <div>
                <p className="text-slate-400 font-medium text-sm mb-1">Full Name</p>
                <p className="text-xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-white to-slate-200">{patient_record.Name}</p>
              </div>
              <div>
                <p className="text-slate-400 font-medium text-sm mb-1">Record ID</p>
                <p className="font-mono text-base font-medium text-blue-200 bg-white/10 px-3 py-1 rounded inline-block">{patient_record.PatientID}</p>
              </div>
              <div>
                <p className="text-slate-400 font-medium text-sm mb-1">Age / Gender</p>
                <p className="text-lg font-bold text-slate-100">{patient_record.Age} yrs • {patient_record.Gender}</p>
              </div>
              <div>
                <p className="text-slate-400 font-medium text-sm mb-1">Scan Date</p>
                <p className="text-lg font-bold text-slate-100">{new Date(patient_record.DateTime).toLocaleDateString()}</p>
              </div>
            </div>
            {patient_record.Symptoms && (
              <div className="mt-8 pt-6 border-t border-white/10 relative z-10">
                <p className="text-slate-400 font-medium text-sm mb-2">Reported Symptoms</p>
                <p className="text-slate-200 italic">{patient_record.Symptoms}</p>
              </div>
            )}
          </div>
        </div>

        {/* Bottom Section: Scans Showcase (3 Columns) */}
        <div className="bg-white rounded-3xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] border border-slate-100 p-8 sm:p-10">
          <h3 className="text-xl font-extrabold text-slate-800 mb-6 flex items-center gap-3">
            <span className="w-8 h-8 rounded-lg bg-blue-100 text-blue-600 flex items-center justify-center">🔎</span> 
            Medical Imaging Analysis
          </h3>
          
          <div className="grid md:grid-cols-3 gap-6">
            
            {/* X-Ray Viewer */}
            <div className="flex flex-col">
              <div className="flex items-center justify-between mb-3 px-1">
                <span className="font-bold text-sm text-slate-600 uppercase tracking-wide">Chest X-Ray (AP/PA)</span>
                <span className="text-xs font-mono bg-slate-100 text-slate-500 px-2 py-0.5 rounded">Input</span>
              </div>
              <div className="flex-1 bg-slate-900 rounded-2xl overflow-hidden border-4 border-slate-100 shadow-inner group aspect-square flex items-center justify-center relative">
                {xrayUrl ? (
                  <img src={xrayUrl} alt="Patient X-Ray" className="w-full h-full object-cover opacity-90 group-hover:opacity-100 transition-opacity" />
                ) : (
                  <span className="text-slate-600 font-medium text-sm">Image Data Unavailable</span>
                )}
              </div>
            </div>

            {/* CT Scan Viewer */}
            <div className="flex flex-col">
              <div className="flex items-center justify-between mb-3 px-1">
                <span className="font-bold text-sm text-slate-600 uppercase tracking-wide">Thoracic CT Scan</span>
                <span className="text-xs font-mono bg-slate-100 text-slate-500 px-2 py-0.5 rounded">Input</span>
              </div>
              <div className="flex-1 bg-slate-900 rounded-2xl overflow-hidden border-4 border-slate-100 shadow-inner group aspect-square flex items-center justify-center relative">
                {ctUrl ? (
                  <img src={ctUrl} alt="Patient CT Scan" className="w-full h-full object-cover opacity-90 group-hover:opacity-100 transition-opacity" />
                ) : (
                   <span className="text-slate-600 font-medium text-sm">Image Data Unavailable</span>
                )}
              </div>
            </div>

            {/* GradCAM Heatmap */}
            <div className="flex flex-col">
              <div className="flex items-center justify-between mb-3 px-1">
                <span className="font-bold text-sm text-blue-600 uppercase tracking-wide flex items-center gap-1">GradCAM Activation</span>
                <span className="text-xs font-mono bg-blue-100 text-blue-600 px-2 py-0.5 rounded font-bold">AI Output</span>
              </div>
              <div className="flex-1 bg-slate-900 rounded-2xl overflow-hidden border-4 border-blue-100 shadow-[0_0_20px_rgba(59,130,246,0.15)] group aspect-square flex items-center justify-center relative">
                {heatmap ? (
                  <img src={`data:image/jpeg;base64,${heatmap}`} alt="GradCAM Heatmap" className="w-full h-full object-cover mix-blend-screen opacity-90 group-hover:opacity-100 transition-opacity" />
                ) : (
                  <div className="text-center px-6">
                    <Loader2 size={32} className="animate-spin text-blue-500 mx-auto mb-3" />
                    <span className="text-slate-400 font-medium text-xs">Generating Class Activation Map...</span>
                  </div>
                )}
              </div>
            </div>

          </div>
          <p className="text-sm font-medium text-slate-500 mt-6 text-center max-w-2xl mx-auto">
            The Class Activation Mapping (GradCAM) highlights the specific subregions in the scan that most heavily influenced the AI ensemble's diagnostic decision.
          </p>
        </div>

      </div>
    </div>
  );
}

