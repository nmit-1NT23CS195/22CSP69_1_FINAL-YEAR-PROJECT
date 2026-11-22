/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        canvas: {
          DEFAULT: '#E9E1F2',
          light: '#F3EEF8',
          dark: '#DDD2EB',
        },
        lavender: {
          50: '#FAF7FD',
          100: '#F4EEFB',
          200: '#E9E1F2',
          300: '#DDD2EB',
          400: '#C7B5DE',
          500: '#AE95CE',
          600: '#8E6EBA',
          700: '#71519C',
          800: '#563D78',
          900: '#3C2A54',
        },
        cream: {
          DEFAULT: '#F8E9C8',
          light: '#FDF8EC',
          border: '#EED9AC',
          dark: '#F0D597',
          deep: '#A36F16',
        },
        teal: {
          DEFAULT: '#DEECEC',
          light: '#F1F7F7',
          border: '#C3DFDF',
          dark: '#B0D3D3',
          deep: '#236767',
        },
        charcoal: {
          DEFAULT: '#242424',
          hover: '#141414',
          soft: '#383838',
          muted: '#66666E',
          faint: '#8C8C96',
        },
        sage: {
          DEFAULT: '#CDE4D6',
          light: '#EAF4EE',
          border: '#B2D8C0',
          dark: '#3B6B4F',
        },
        peach: {
          DEFAULT: '#FDE4D3',
          light: '#FFF2EB',
          border: '#F9CCA9',
          dark: '#A65328',
        },
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
      boxShadow: {
        'soft-sm': '0 2px 8px rgba(36, 36, 36, 0.04)',
        'soft': '0 8px 24px rgba(36, 36, 36, 0.05)',
        'soft-lg': '0 16px 36px rgba(36, 36, 36, 0.07)',
        'soft-xl': '0 24px 50px rgba(36, 36, 36, 0.09)',
        'button': '0 4px 14px rgba(36, 36, 36, 0.18)',
        'button-hover': '0 6px 20px rgba(36, 36, 36, 0.28)',
      },
      animation: {
        'fade-up': 'fadeUp 0.5s cubic-bezier(0.16, 1, 0.3, 1) forwards',
        'fade-in': 'fadeIn 0.4s ease-out forwards',
        'float-slow': 'floatSlow 7s ease-in-out infinite',
        'float-reverse': 'floatReverse 8s ease-in-out infinite',
        'gentle-spin': 'spinSlow 20s linear infinite',
        'pulse-subtle': 'pulseSubtle 4s ease-in-out infinite',
      },
      keyframes: {
        fadeUp: {
          '0%': { opacity: '0', transform: 'translateY(14px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        fadeIn: {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        floatSlow: {
          '0%, 100%': { transform: 'translateY(0px) rotate(0deg)' },
          '50%': { transform: 'translateY(-10px) rotate(3deg)' },
        },
        floatReverse: {
          '0%, 100%': { transform: 'translateY(0px) rotate(0deg)' },
          '50%': { transform: 'translateY(8px) rotate(-3deg)' },
        },
        spinSlow: {
          '0%': { transform: 'rotate(0deg)' },
          '100%': { transform: 'rotate(360deg)' },
        },
        pulseSubtle: {
          '0%, 100%': { opacity: '0.4', transform: 'scale(1)' },
          '50%': { opacity: '0.7', transform: 'scale(1.03)' },
        },
      },
      borderRadius: {
        '2.5xl': '1.25rem',
        '4xl': '2rem',
        '5xl': '2.5rem',
      },
    },
  },
  plugins: [],
}
