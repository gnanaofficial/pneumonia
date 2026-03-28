import { useState } from 'react';
import { UploadForm } from './components/UploadForm';
import { ResultsDashboard } from './components/ResultsDashboard';
import type { ApiResponse } from './types';
import { Stethoscope, Activity, Settings } from 'lucide-react';

function App() {
  const [result, setResult] = useState<ApiResponse | null>(null);
  const [xrayUrl, setXrayUrl] = useState<string | null>(null);
  const [ctUrl, setCtUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="bg-white/80 backdrop-blur-md sticky top-0 z-50 border-b border-slate-200">
        <div className="max-w-6xl mx-auto px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-blue-600 flex items-center justify-center text-white shadow-lg shadow-blue-500/30">
              <Stethoscope size={24} />
            </div>
            <h1 className="text-xl font-bold bg-gradient-to-r from-blue-700 to-indigo-600 bg-clip-text text-transparent">
              PulmoAI Diagnostics
            </h1>
          </div>
          <nav className="flex gap-4">
            <button className="text-sm font-medium text-slate-600 hover:text-blue-600 flex items-center gap-2 transition-colors">
              <Activity size={18} /> History
            </button>
            <button className="text-sm font-medium text-slate-600 hover:text-blue-600 flex items-center gap-2 transition-colors">
              <Settings size={18} /> Settings
            </button>
          </nav>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-12 w-full flex-1 flex flex-col items-center">
        <div className="text-center max-w-2xl mb-12">
          <h2 className="text-4xl font-extrabold text-slate-900 mb-4 tracking-tight">
            AI-Powered Pneumonia Detection
          </h2>
          <p className="text-lg text-slate-600">
            Upload chest X-ray or CT scans for instant, highly accurate diagnostic support powered by our ensemble of deep learning models.
          </p>
        </div>

        <div className="w-full flex justify-center">
          {!result && !loading && (
            <UploadForm setLoading={setLoading} setResult={setResult} setXrayUrl={setXrayUrl} setCtUrl={setCtUrl} />
          )}
          
          {result && !loading && (
            <ResultsDashboard 
                data={result} 
                xrayUrl={xrayUrl} 
                ctUrl={ctUrl} 
                onReset={() => {
                    setResult(null);
                    setXrayUrl(null);
                    setCtUrl(null);
                }} 
            />
          )}
          
          {loading && (
            <div className="mt-8 flex flex-col items-center justify-center gap-6 min-h-[300px]">
              <div className="w-16 h-16 border-4 border-slate-200 border-t-blue-600 rounded-full animate-spin"></div>
              <div className="text-center">
                <span className="font-semibold text-xl text-slate-800 block mb-1">Analyzing Scan...</span>
                <span className="text-slate-500">Running through ResNet, DenseNet, and EfficientNet ensemble</span>
              </div>
            </div>
          )}
        </div>
      </main>

      <footer className="py-8 text-center text-sm text-slate-400 border-t border-slate-200 mt-auto">
        <p>For diagnostic support purposes only. Not a substitute for professional medical advice.</p>
      </footer>
    </div>
  );
}

export default App;
