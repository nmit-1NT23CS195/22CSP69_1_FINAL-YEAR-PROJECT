import React, { useState } from 'react';
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Loader2,
  Lock,
  Mail,
  Sparkles,
  User,
} from 'lucide-react';
import { API_BASE_URL } from '../config/api';
import { useApp } from '../context/AppContext';

export default function LoginPage({ nextTarget = '/onboarding', onNavigate }) {
  const { loginSuccess } = useApp();

  const [tab, setTab] = useState('login'); // 'login' | 'register'
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [demoLoading, setDemoLoading] = useState(false);
  const [error, setError] = useState('');

  const routeAfterAuth = (meData) => {
    if (nextTarget === '/ats') {
      onNavigate('/ats');
      return;
    }
    if (meData?.has_profile) {
      onNavigate('/dashboard');
    } else {
      onNavigate('/onboarding');
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    if (tab === 'register' && !fullName.trim()) {
      setError('Please enter your full name.');
      return;
    }
    if (!email.trim() || !password) {
      setError('Please enter your email and password.');
      return;
    }

    setLoading(true);
    try {
      const endpoint = tab === 'register' ? '/api/auth/register' : '/api/auth/login';
      const body =
        tab === 'register'
          ? { full_name: fullName.trim(), email: email.trim(), password }
          : { email: email.trim(), password };

      const res = await fetch(`${API_BASE_URL}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });

      const raw = await res.text();
      let data = null;
      try {
        data = JSON.parse(raw);
      } catch {}

      if (!res.ok) {
        throw new Error(data?.detail || raw || `Authentication failed (${res.status})`);
      }

      const meData = await loginSuccess(data.token, data.user);
      routeAfterAuth(meData);
    } catch (err) {
      setError(err.message || 'Authentication failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleDemoLogin = async () => {
    setError('');
    setDemoLoading(true);
    try {
      const res = await fetch(`${API_BASE_URL}/api/auth/demo`, { method: 'POST' });
      const raw = await res.text();
      let data = null;
      try {
        data = JSON.parse(raw);
      } catch {}
      if (!res.ok) {
        throw new Error(data?.detail || raw || `Demo login failed (${res.status})`);
      }
      const meData = await loginSuccess(data.token, data.user);
      routeAfterAuth(meData);
    } catch (err) {
      setError(err.message || 'Demo login failed.');
    } finally {
      setDemoLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#F5F4F8] text-[#141418] flex flex-col">
      {/* Top nav */}
      <nav className="px-6 sm:px-10 py-5 flex items-center justify-between max-w-5xl mx-auto w-full">
        <button
          type="button"
          onClick={() => onNavigate('/')}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-white border border-slate-200/80 text-slate-700 hover:bg-slate-50 hover:text-slate-900 text-sm font-medium shadow-xs transition"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to Home</span>
        </button>

        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded-xl bg-zinc-900 flex items-center justify-center text-white font-black text-sm">
            P
          </div>
          <span className="text-base font-extrabold tracking-tight">PlaceBuddy</span>
        </div>
      </nav>

      {/* Main Auth Card */}
      <div className="flex-1 flex items-center justify-center px-4 pb-16">
        <div className="w-full max-w-md bg-white rounded-3xl border border-slate-200/80 shadow-sm p-7 sm:p-9 animate-fade-up">
          <div className="text-center mb-6">
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#FAF9FC] border border-slate-200/80 text-[11px] font-bold text-slate-600 mb-3">
              <Sparkles className="w-3 h-3 text-[#A36F16]" />
              {nextTarget === '/ats' ? 'Continuing to Cognitive ATS' : 'Student Readiness Portal'}
            </span>
            <h1 className="text-2xl font-black text-[#141418] tracking-tight">
              {tab === 'login' ? 'Sign in to PlaceBuddy' : 'Create Student Account'}
            </h1>
            <p className="text-xs text-slate-500 mt-1">
              All assessments, resume parses, and PRS snapshots stay isolated to your student profile.
            </p>
          </div>

          {/* Tabs */}
          <div className="grid grid-cols-2 gap-1.5 bg-[#FAF9FC] p-1 rounded-2xl border border-slate-200/80 mb-6">
            <button
              type="button"
              onClick={() => { setTab('login'); setError(''); }}
              className={`py-2 rounded-xl text-xs font-bold transition-all ${
                tab === 'login' ? 'bg-white text-[#141418] shadow-sm border border-slate-200/60' : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => { setTab('register'); setError(''); }}
              className={`py-2 rounded-xl text-xs font-bold transition-all ${
                tab === 'register' ? 'bg-white text-[#141418] shadow-sm border border-slate-200/60' : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              Create Account
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            {tab === 'register' && (
              <div>
                <label className="block text-[11px] font-bold text-slate-500 uppercase tracking-wider mb-1.5">
                  Full Name
                </label>
                <div className="relative">
                  <User className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="e.g. Aarav Sharma"
                    className="w-full pl-10 pr-4 py-3 rounded-xl bg-[#FAF9FC] border border-slate-200 text-sm font-medium text-[#141418] focus:outline-none focus:ring-2 focus:ring-zinc-900/15 focus:bg-white"
                  />
                </div>
              </div>
            )}

            <div>
              <label className="block text-[11px] font-bold text-slate-500 uppercase tracking-wider mb-1.5">
                Email Address
              </label>
              <div className="relative">
                <Mail className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
                <input
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="student@nmit.ac.in"
                  className="w-full pl-10 pr-4 py-3 rounded-xl bg-[#FAF9FC] border border-slate-200 text-sm font-medium text-[#141418] focus:outline-none focus:ring-2 focus:ring-zinc-900/15 focus:bg-white"
                />
              </div>
            </div>

            <div>
              <label className="block text-[11px] font-bold text-slate-500 uppercase tracking-wider mb-1.5">
                Password
              </label>
              <div className="relative">
                <Lock className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full pl-10 pr-4 py-3 rounded-xl bg-[#FAF9FC] border border-slate-200 text-sm font-medium text-[#141418] focus:outline-none focus:ring-2 focus:ring-zinc-900/15 focus:bg-white"
                />
              </div>
            </div>

            {error && (
              <div className="flex items-start gap-2 rounded-xl bg-[#FFF2EB] border border-[#F9CCA9] px-3.5 py-2.5 text-xs font-semibold text-rose-700">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{error}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={loading || demoLoading}
              className="w-full flex items-center justify-center gap-2 py-3.5 px-5 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white text-sm font-bold transition-colors disabled:opacity-50"
            >
              {loading ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <>
                  <span>{tab === 'login' ? 'Sign In' : 'Create Account'}</span>
                  <ArrowRight className="w-4 h-4" />
                </>
              )}
            </button>
          </form>

          <div className="my-5 flex items-center gap-3">
            <div className="flex-1 h-px bg-slate-200" />
            <span className="text-[10px] font-bold text-slate-400 uppercase tracking-widest">or</span>
            <div className="flex-1 h-px bg-slate-200" />
          </div>

          <button
            type="button"
            onClick={handleDemoLogin}
            disabled={loading || demoLoading}
            className="w-full flex items-center justify-center gap-2 py-3 px-4 rounded-xl bg-white hover:bg-slate-50 border border-slate-200/80 text-[#141418] text-xs font-bold shadow-xs transition-colors disabled:opacity-50"
          >
            {demoLoading ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <>
                <Sparkles className="w-3.5 h-3.5 text-[#A36F16]" />
                <span>Quick Demo Login (demo.student@nmit.ac.in)</span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
