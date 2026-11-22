import React, { useEffect, useState, useRef } from 'react';

// Tiny 4-point sparkle star
function StarGlyph({ className = "w-4 h-4 text-charcoal/20", style }) {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" className={className} style={style}>
      <path d="M12 0L14.5 9.5L24 12L14.5 14.5L12 24L9.5 14.5L0 12L9.5 9.5L12 0Z" />
    </svg>
  );
}

// Delicate paper plane motif
function PaperPlaneGlyph({ className = "w-5 h-5 text-charcoal/15", style }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" className={className} style={style}>
      <path d="M22 2L11 13" />
      <path d="M22 2L15 22L11 13L2 9L22 2Z" />
    </svg>
  );
}

// Delicate mini orbit circle
function OrbitGlyph({ className = "w-6 h-6 text-charcoal/15", style }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" className={className} style={style}>
      <circle cx="12" cy="12" r="9" strokeDasharray="3 3" />
      <circle cx="18" cy="8" r="2" fill="currentColor" />
    </svg>
  );
}

export default function AmbientBackground() {
  const [mousePos, setMousePos] = useState({ x: 0, y: 0 });
  const [isHoveringStar, setIsHoveringStar] = useState(false);
  const [companionTip, setCompanionTip] = useState(false);
  const rafRef = useRef(null);

  useEffect(() => {
    // Check reduced motion
    const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReducedMotion) return;

    const handleMouseMove = (e) => {
      // Gentle normalized mouse coords from -1 to 1
      const x = (e.clientX / window.innerWidth - 0.5) * 2;
      const y = (e.clientY / window.innerHeight - 0.5) * 2;

      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      rafRef.current = requestAnimationFrame(() => {
        setMousePos({ x, y });
      });
    };

    window.addEventListener('mousemove', handleMouseMove, { passive: true });
    return () => {
      window.removeEventListener('mousemove', handleMouseMove);
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  // Parallax offsets
  const shiftSlowX = mousePos.x * 12;
  const shiftSlowY = mousePos.y * 12;
  const shiftFastX = mousePos.x * -20;
  const shiftFastY = mousePos.y * -20;

  return (
    <div className="fixed inset-0 overflow-hidden pointer-events-none z-0 select-none">
      {/* ── 1. Soft Ambient Shape Clouds ─────────────────────────────── */}
      {/* Warm Cream Glow (Top Right) */}
      <div
        className="absolute rounded-full transition-transform duration-1000 ease-out"
        style={{
          width: '540px',
          height: '540px',
          top: '-120px',
          right: '-100px',
          background: 'radial-gradient(circle, rgba(248, 233, 200, 0.65) 0%, rgba(233, 225, 242, 0) 70%)',
          filter: 'blur(50px)',
          transform: `translate(${shiftSlowX}px, ${shiftSlowY}px)`,
        }}
      />

      {/* Pale Teal Glow (Center Left) */}
      <div
        className="absolute rounded-full transition-transform duration-1000 ease-out"
        style={{
          width: '520px',
          height: '520px',
          top: '32%',
          left: '-140px',
          background: 'radial-gradient(circle, rgba(222, 236, 236, 0.75) 0%, rgba(233, 225, 242, 0) 70%)',
          filter: 'blur(60px)',
          transform: `translate(${shiftFastX}px, ${shiftFastY}px)`,
        }}
      />

      {/* Soft Deeper Lavender Cloud (Bottom Right) */}
      <div
        className="absolute rounded-full transition-transform duration-1000 ease-out"
        style={{
          width: '600px',
          height: '600px',
          bottom: '-160px',
          right: '5%',
          background: 'radial-gradient(circle, rgba(221, 210, 235, 0.7) 0%, rgba(233, 225, 242, 0) 70%)',
          filter: 'blur(70px)',
          transform: `translate(${shiftSlowX * 1.5}px, ${shiftSlowY * 1.5}px)`,
        }}
      />

      {/* Soft Muted Peach Spark (Top Left) */}
      <div
        className="absolute rounded-full transition-transform duration-1000 ease-out"
        style={{
          width: '380px',
          height: '380px',
          top: '8%',
          left: '18%',
          background: 'radial-gradient(circle, rgba(253, 228, 211, 0.45) 0%, rgba(233, 225, 242, 0) 70%)',
          filter: 'blur(55px)',
          transform: `translate(${shiftFastX * 0.7}px, ${shiftFastY * 0.7}px)`,
        }}
      />

      {/* ── 2. Subtle Geometric Grid Pattern (Very Low Contrast) ────── */}
      <div
        className="absolute inset-0 opacity-[0.28]"
        style={{
          backgroundImage: `
            radial-gradient(circle, rgba(36, 36, 36, 0.12) 1px, transparent 1px)
          `,
          backgroundSize: '36px 36px',
          transform: `translate(${shiftSlowX * 0.25}px, ${shiftSlowY * 0.25}px)`,
        }}
      />

      {/* ── 3. Floating Mini-Elements (Constellation) ───────────────── */}

      {/* Star 1 (Top Left) */}
      <div
        className="absolute top-[14%] left-[6%] animate-gentle-float text-charcoal/20"
        style={{ transform: `translate(${shiftFastX * 0.6}px, ${shiftFastY * 0.6}px)` }}
      >
        <StarGlyph className="w-5 h-5" />
      </div>

      {/* Mini Dot Cluster (Top Middle) */}
      <div
        className="absolute top-[8%] left-[45%] flex gap-1.5 opacity-25"
        style={{ transform: `translate(${shiftSlowX}px, ${shiftSlowY}px)` }}
      >
        <span className="w-1.5 h-1.5 rounded-full bg-charcoal animate-twinkle" />
        <span className="w-1 h-1 rounded-full bg-charcoal animate-twinkle" style={{ animationDelay: '1s' }} />
        <span className="w-1.5 h-1.5 rounded-full bg-charcoal animate-twinkle" style={{ animationDelay: '2s' }} />
      </div>

      {/* Star 2 (Top Right) */}
      <div
        className="absolute top-[18%] right-[8%] animate-gentle-drift text-charcoal/25"
        style={{ transform: `translate(${shiftFastX * 0.8}px, ${shiftFastY * 0.8}px)` }}
      >
        <StarGlyph className="w-6 h-6 animate-twinkle" />
      </div>

      {/* Floating Paper Plane (Mid-Right Margin) */}
      <div
        className="absolute top-[48%] right-[4%] animate-gentle-float text-charcoal/20 rotate-[-12deg]"
        style={{
          transform: `translate(${shiftSlowX * 1.2}px, ${shiftSlowY * 1.2}px) rotate(-12deg)`,
          animationDelay: '1.5s',
        }}
      >
        <PaperPlaneGlyph className="w-7 h-7" />
      </div>

      {/* Mini Orbit Circle (Mid-Left Margin) */}
      <div
        className="absolute top-[62%] left-[4%] animate-gentle-float text-charcoal/20"
        style={{
          transform: `translate(${shiftFastX * 0.9}px, ${shiftFastY * 0.9}px)`,
          animationDelay: '3s',
        }}
      >
        <OrbitGlyph className="w-7 h-7" />
      </div>

      {/* Tiny Sparkle (Bottom Left) */}
      <div
        className="absolute bottom-[18%] left-[10%] animate-gentle-drift text-charcoal/20"
        style={{ transform: `translate(${shiftSlowX}px, ${shiftSlowY}px)` }}
      >
        <StarGlyph className="w-4 h-4 animate-twinkle" style={{ animationDelay: '1.2s' }} />
      </div>

      {/* Soft Floating Ring Outline (Bottom Center) */}
      <div
        className="absolute bottom-[8%] left-[40%] w-8 h-8 rounded-full border border-charcoal/15 opacity-40 animate-gentle-float"
        style={{
          transform: `translate(${shiftFastX * 0.5}px, ${shiftFastY * 0.5}px)`,
          animationDelay: '2.5s',
        }}
      />

      {/* ── 4. Interactive Micro-Elements (Pointer Events Auto in Margins) ── */}
      {/* Interactive spinning star in bottom-right margin */}
      <div
        className="absolute bottom-6 right-6 pointer-events-auto hidden md:flex items-center gap-2 group cursor-pointer"
        onMouseEnter={() => setIsHoveringStar(true)}
        onMouseLeave={() => setIsHoveringStar(false)}
        onClick={() => setCompanionTip(prev => !prev)}
        title="PlaceBuddy Ambient Spark"
      >
        {companionTip && (
          <div className="bg-white/95 backdrop-blur-md border border-[#242424]/10 rounded-2xl px-3.5 py-1.5 shadow-soft text-xs text-charcoal font-medium animate-fade-up">
            ✨ Consistency beats cramming!
          </div>
        )}
        <div
          className={`w-9 h-9 rounded-full bg-white/70 border border-[#242424]/10 shadow-soft-sm flex items-center justify-center transition-all duration-300 ${
            isHoveringStar ? 'scale-110 bg-white shadow-soft rotate-90 text-charcoal' : 'text-charcoal/50'
          }`}
        >
          <StarGlyph className="w-4 h-4" />
        </div>
      </div>
    </div>
  );
}
