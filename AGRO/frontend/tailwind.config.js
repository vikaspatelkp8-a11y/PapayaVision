/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        papaya: {
          50: '#fff9f0',
          100: '#ffefdb',
          200: '#fedab6',
          300: '#fdbd85',
          400: '#fa944c',
          500: '#f46b1c', // Signature rich papaya orange pulp
          600: '#e54f10',
          700: '#be380e',
          800: '#972d13',
          900: '#7a2713',
          950: '#421107',
          pulp: '#ff671f',
          ripe: '#f59e0b',
          fresh: '#10b981',
          leaf: '#1b4332',
          leafLight: '#2d6a4f',
          accent: '#40916c',
          gold: '#fbbf24',
          dark: '#1e140d'
        },
        agro: {
          950: '#021e10',
          900: '#052e16',
          800: '#064e3b',
          700: '#047857',
          600: '#059669',
          500: '#10b981',
          400: '#34d399',
          300: '#6ee7b7',
          200: '#a7f3d0',
          100: '#d1fae5',
          50: '#ecfdf5',
          dark: '#064e3b',
          light: '#10b981',
          accent: '#84cc16',
          bg: '#f8fafc',
          card: '#ffffff',
          charcoal: '#0b1310'
        }
      },
      fontFamily: {
        sans: ['Inter', 'sans-serif'],
        display: ['Poppins', 'sans-serif'],
      },
      boxShadow: {
        'glow-papaya': '0 0 30px -4px rgba(244, 107, 28, 0.45)',
        'glow-papaya-gold': '0 0 30px -4px rgba(251, 191, 36, 0.4)',
        'glow-leaf': '0 0 25px -5px rgba(45, 106, 79, 0.35)',
        'glow-emerald': '0 0 25px -5px rgba(16, 185, 129, 0.35)',
        'glow-lime': '0 0 25px -5px rgba(132, 204, 22, 0.35)',
        'glow-amber': '0 0 25px -5px rgba(245, 158, 11, 0.35)',
        'glow-rose': '0 0 25px -5px rgba(244, 63, 94, 0.35)',
        'glass': '0 8px 32px 0 rgba(44, 24, 16, 0.08)',
        'glass-hover': '0 12px 40px 0 rgba(244, 107, 28, 0.18)',
      },
      keyframes: {
        scan: {
          '0%': { top: '0%' },
          '50%': { top: '96%' },
          '100%': { top: '0%' },
        },
        shimmer: {
          '0%': { backgroundPosition: '-200% 0' },
          '100%': { backgroundPosition: '200% 0' },
        },
        pulseGlow: {
          '0%, 100%': { opacity: '0.6', transform: 'scale(1)' },
          '50%': { opacity: '1', transform: 'scale(1.02)' },
        }
      },
      animation: {
        scan: 'scan 2.4s ease-in-out infinite',
        shimmer: 'shimmer 2.5s infinite linear',
        'pulse-glow': 'pulseGlow 2s ease-in-out infinite',
      }
    },
  },
  plugins: [],
}
