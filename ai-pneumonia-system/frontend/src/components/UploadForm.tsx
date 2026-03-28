import { useState } from 'react';
import { UploadCloud, FileImage, User, Calendar, Activity } from 'lucide-react';
import type { ApiResponse } from '../types';

export function UploadForm({ setLoading, setResult, setXrayUrl, setCtUrl }: { setLoading: (l: boolean) => void, setResult: (r: ApiResponse) => void, setXrayUrl: (u: string) => void, setCtUrl: (u: string) => void }) {
  const [xrayFile, setXrayFile] = useState<File | null>(null);
  const [ctFile, setCtFile] = useState<File | null>(null);
  const [name, setName] = useState('');
  const [age, setAge] = useState('');
  const [gender, setGender] = useState('Male');
  const [symptoms, setSymptoms] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!xrayFile || !ctFile) {
        alert("Please upload both X-Ray and CT Scans");
        return;
    }

    setLoading(true);
    const formData = new FormData();
    formData.append('name', name);
    formData.append('age', age);
    formData.append('gender', gender);
    formData.append('symptoms', symptoms);
    formData.append('xray_image', xrayFile);
    formData.append('ct_image', ctFile);

    try {
      const response = await fetch('http://localhost:8000/api/predict', {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      if (data.success) {
        const toBase64 = (f: File) => new Promise<string>((resolve) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result as string);
          reader.readAsDataURL(f);
        });
        const xUrl = await toBase64(xrayFile!);
        const cUrl = await toBase64(ctFile!);
        
        setXrayUrl(xUrl);
        setCtUrl(cUrl);
        setResult(data);
      } else {
        alert(data.detail || 'Prediction failed');
      }
    } catch (err) {
      alert('Network error or server is down');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-white rounded-2xl shadow-xl shadow-slate-200/50 border border-slate-100 p-8 w-full max-w-2xl mx-auto">
      <h3 className="text-2xl font-bold text-slate-800 mb-6 flex items-center gap-2">
        <Activity className="text-blue-500" /> Patient Details
      </h3>
      <form onSubmit={handleSubmit} className="space-y-6">
        <div className="grid grid-cols-2 gap-4">
          <div className="col-span-2 sm:col-span-1">
            <label className="block text-sm font-medium text-slate-700 mb-1">Full Name</label>
            <div className="relative">
              <User className="absolute left-3 top-3 text-slate-400" size={18} />
              <input required type="text" value={name} onChange={e => setName(e.target.value)} className="w-full pl-10 pr-4 py-2 bg-slate-50 border border-slate-200 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all outline-none" placeholder="John Doe" />
            </div>
          </div>
          <div className="col-span-1">
            <label className="block text-sm font-medium text-slate-700 mb-1">Age</label>
            <div className="relative">
              <Calendar className="absolute left-3 top-3 text-slate-400" size={18} />
              <input required type="number" value={age} onChange={e => setAge(e.target.value)} className="w-full pl-10 pr-4 py-2 bg-slate-50 border border-slate-200 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all outline-none" placeholder="45" />
            </div>
          </div>
          <div className="col-span-1">
            <label className="block text-sm font-medium text-slate-700 mb-1">Gender</label>
            <select value={gender} onChange={e => setGender(e.target.value)} className="w-full px-4 py-2 bg-slate-50 border border-slate-200 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all outline-none">
              <option>Male</option>
              <option>Female</option>
              <option>Other</option>
            </select>
          </div>
          <div className="col-span-2">
            <label className="block text-sm font-medium text-slate-700 mb-1">Symptoms (Optional)</label>
            <textarea value={symptoms} onChange={e => setSymptoms(e.target.value)} className="w-full px-4 py-2 bg-slate-50 border border-slate-200 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all outline-none resize-none h-24" placeholder="Cough, fever, shortness of breath..." />
          </div>
        </div>

        <div className="border-t border-slate-100 pt-6">
          <label className="block text-sm font-medium text-slate-700 mb-3">Upload Scans (Required: Both X-Ray and CT)</label>
          <div className="grid grid-cols-2 gap-4">
            
            {/* X-Ray Upload */}
            <div className="relative group cursor-pointer h-48">
              <input required type="file" accept="image/png, image/jpeg, image/jpg" onChange={e => setXrayFile(e.target.files?.[0] || null)} className="absolute inset-0 w-full h-full opacity-0 cursor-pointer z-10" />
              <div className={`h-full border-2 border-dashed rounded-xl p-4 flex flex-col items-center justify-center transition-all ${xrayFile ? 'border-blue-500 bg-blue-50/50' : 'border-slate-300 bg-slate-50 group-hover:border-blue-400 group-hover:bg-blue-50/30'}`}>
                {xrayFile ? (
                  <>
                    <div className="w-12 h-12 bg-blue-100 text-blue-600 rounded-full flex items-center justify-center mb-3"><FileImage size={24} /></div>
                    <p className="font-semibold text-slate-800 text-sm text-center truncate w-full">{xrayFile.name}</p>
                    <p className="text-xs text-slate-500 mt-1">{(xrayFile.size / 1024 / 1024).toFixed(2)} MB</p>
                  </>
                ) : (
                  <>
                    <div className="w-12 h-12 bg-white shadow-sm border border-slate-100 text-slate-400 rounded-full flex items-center justify-center mb-3 group-hover:text-blue-500 group-hover:scale-110 transition-transform"><UploadCloud size={24} /></div>
                    <p className="font-semibold text-slate-700 mb-1 text-sm text-center">Chest X-Ray</p>
                    <p className="text-xs text-slate-500">PNG/JPG</p>
                  </>
                )}
              </div>
            </div>

            {/* CT Scan Upload */}
            <div className="relative group cursor-pointer h-48">
              <input required type="file" accept="image/png, image/jpeg, image/jpg" onChange={e => setCtFile(e.target.files?.[0] || null)} className="absolute inset-0 w-full h-full opacity-0 cursor-pointer z-10" />
              <div className={`h-full border-2 border-dashed rounded-xl p-4 flex flex-col items-center justify-center transition-all ${ctFile ? 'border-purple-500 bg-purple-50/50' : 'border-slate-300 bg-slate-50 group-hover:border-purple-400 group-hover:bg-purple-50/30'}`}>
                {ctFile ? (
                  <>
                    <div className="w-12 h-12 bg-purple-100 text-purple-600 rounded-full flex items-center justify-center mb-3"><FileImage size={24} /></div>
                    <p className="font-semibold text-slate-800 text-sm text-center truncate w-full">{ctFile.name}</p>
                    <p className="text-xs text-slate-500 mt-1">{(ctFile.size / 1024 / 1024).toFixed(2)} MB</p>
                  </>
                ) : (
                  <>
                    <div className="w-12 h-12 bg-white shadow-sm border border-slate-100 text-slate-400 rounded-full flex items-center justify-center mb-3 group-hover:text-purple-500 group-hover:scale-110 transition-transform"><UploadCloud size={24} /></div>
                    <p className="font-semibold text-slate-700 mb-1 text-sm text-center">CT Scan</p>
                    <p className="text-xs text-slate-500">PNG/JPG</p>
                  </>
                )}
              </div>
            </div>

          </div>
        </div>

        <button type="submit" disabled={!xrayFile || !ctFile} className="w-full bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white font-bold py-3 px-6 rounded-lg shadow-lg shadow-blue-500/30 transition-all active:scale-[0.98]">
          Analyze Scans
        </button>
      </form>
    </div>
  );
}
