import React from 'react';
import { 
  Sprout, 
  LayoutDashboard, 
  Sparkles, 
  Cpu,
  History as HistoryIcon
} from 'lucide-react';

export default function Navbar({ activePage, setActivePage, serverStatus }) {
  const navItems = [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { id: 'predict', label: 'Predict Yield', icon: Sparkles },
    { id: 'model-intelligence', label: 'Model Intelligence', icon: Cpu },
    { id: 'history', label: 'History', icon: HistoryIcon },
  ];

  return (
    <header className="nav-entrance" style={{
      position: 'sticky',
      top: 0,
      zIndex: 50,
      background: 'rgba(255, 255, 255, 0.95)',
      backdropFilter: 'blur(12px)',
      WebkitBackdropFilter: 'blur(12px)',
      borderBottom: '1px solid var(--border-subtle)',
      padding: '0 24px',
      height: '64px',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      boxShadow: '0 1px 3px rgba(0, 0, 0, 0.03)'
    }}>
      {/* Brand */}
      <div 
        onClick={() => setActivePage('dashboard')}
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '10px',
          cursor: 'pointer'
        }}
      >
        <div style={{
          width: '36px',
          height: '36px',
          borderRadius: '8px',
          background: 'var(--forest-primary)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          color: '#ffffff'
        }}>
          <Sprout style={{ width: '20px', height: '20px' }} />
        </div>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span style={{ fontSize: '18px', fontWeight: 800, letterSpacing: '-0.02em', color: 'var(--forest-primary)' }}>
              Rice<span style={{ color: 'var(--emerald-primary)' }}>AI</span>
            </span>
            <span className="badge badge-emerald" style={{ fontSize: '9px', padding: '1px 6px' }}>
              WBTL-ConvLSTM
            </span>
          </div>
          <span style={{ fontSize: '10px', color: 'var(--text-muted)', letterSpacing: '0.02em', display: 'block', marginTop: '-2px' }}>
            Precision Rice Yield Intelligence
          </span>
        </div>
      </div>

      {/* 4-Item Navigation */}
      <nav style={{ 
        display: 'flex', 
        gap: '4px', 
        background: '#f1f5f9', 
        padding: '3px', 
        borderRadius: '8px', 
        border: '1px solid var(--border-subtle)' 
      }}>
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activePage === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setActivePage(item.id)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '6px',
                padding: '6px 14px',
                borderRadius: '6px',
                border: 'none',
                background: isActive ? '#ffffff' : 'transparent',
                color: isActive ? 'var(--forest-primary)' : 'var(--text-muted)',
                fontWeight: isActive ? 700 : 500,
                fontSize: '12px',
                cursor: 'pointer',
                transition: 'all 0.15s ease',
                outline: 'none',
                boxShadow: isActive ? '0 1px 3px rgba(0,0,0,0.08)' : 'none'
              }}
            >
              <Icon style={{ width: '15px', height: '15px', color: isActive ? 'var(--forest-primary)' : 'var(--text-dim)' }} />
              {item.label}
            </button>
          );
        })}
      </nav>

      {/* Engine Status Indicator */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        gap: '7px',
        padding: '4px 11px',
        borderRadius: '20px',
        background: serverStatus ? 'var(--emerald-bg)' : 'var(--rose-bg)',
        border: `1px solid ${serverStatus ? 'var(--emerald-border)' : '#fecaca'}`
      }}>
        <div style={{
          width: '7px',
          height: '7px',
          borderRadius: '50%',
          background: serverStatus ? '#059669' : '#dc2626'
        }} />
        <span style={{ fontSize: '11px', fontWeight: 600, color: serverStatus ? '#047857' : '#b91c1c' }}>
          {serverStatus ? 'Model Live' : 'Connecting...'}
        </span>
      </div>
    </header>
  );
}
