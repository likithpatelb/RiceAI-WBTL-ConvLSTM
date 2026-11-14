import React from 'react';
import { 
  Globe2, 
  Layers, 
  Filter, 
  Cpu, 
  TrendingUp, 
  Sparkles
} from 'lucide-react';

export default function PipelineBanner({ selectedCount = 11, totalCount = 59 }) {
  const steps = [
    {
      step: '01',
      title: 'Satellite Data',
      count: 'Multi-Band Sentinel',
      desc: 'Google Earth Engine & GeoTIFF Rasters',
      icon: Globe2,
      badge: 'Spatial Input',
      badgeClass: 'badge-neutral'
    },
    {
      step: '02',
      title: 'GEE / GeoTIFF Processing',
      count: '4 Bands (NDVI/EVI)',
      desc: 'Spatio-Temporal Grid Rasterization',
      icon: Layers,
      badge: 'Preprocessing',
      badgeClass: 'badge-cyan'
    },
    {
      step: '03',
      title: 'SA-BSOA Feature Selection',
      count: `${selectedCount} / ${totalCount} Retained`,
      desc: 'Self-Adaptive Beetle Swarm Subset',
      icon: Filter,
      badge: '18.6% Selected',
      badgeClass: 'badge-amber'
    },
    {
      step: '04',
      title: 'WBTL Branch',
      count: 'Tabular & Spatial',
      desc: 'Weight-Based Transfer Learning',
      icon: Cpu,
      badge: 'Feature Fusion',
      badgeClass: 'badge-emerald'
    },
    {
      step: '05',
      title: 'ConvLSTM Engine',
      count: '3-Season Sequence',
      desc: 'Kharif → Rabi → Zaid Memory Cells',
      icon: Sparkles,
      badge: 'Temporal LSTM',
      badgeClass: 'badge-emerald'
    },
    {
      step: '06',
      title: 'Yield & SHAP Output',
      count: 'R² 0.9936 Accuracy',
      desc: 'Yield Forecast + Feature Attributions',
      icon: TrendingUp,
      badge: 'Inference & XAI',
      badgeClass: 'badge-emerald'
    }
  ];

  return (
    <div className="card card-featured" style={{ marginBottom: '24px' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '16px', flexWrap: 'wrap', gap: '12px' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
            <span className="badge badge-emerald">Research Framework</span>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Zero-Data Leakage Pipeline</span>
          </div>
          <h3 style={{ fontSize: '16px', fontWeight: 700, color: 'var(--forest-primary)' }}>
            End-to-End Spatio-Temporal AI Inference Pipeline
          </h3>
        </div>
        <span className="badge badge-cyan">WBTL-ConvLSTM Architecture</span>
      </div>

      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
        gap: '10px'
      }}>
        {steps.map((item, idx) => {
          const Icon = item.icon;
          return (
            <div key={idx} style={{
              background: '#f8fafc',
              border: '1px solid var(--border-subtle)',
              borderRadius: '8px',
              padding: '12px',
              position: 'relative'
            }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
                <span className="font-mono" style={{ fontSize: '10px', fontWeight: 700, color: 'var(--text-muted)' }}>
                  {item.step}
                </span>
                <span className={`badge ${item.badgeClass}`} style={{ fontSize: '9px', padding: '1px 5px' }}>
                  {item.badge}
                </span>
              </div>
              
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '4px' }}>
                <Icon style={{ width: '15px', height: '15px', color: 'var(--forest-primary)' }} />
                <span style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-primary)' }}>
                  {item.title}
                </span>
              </div>

              <div style={{ fontSize: '11px', fontWeight: 700, color: 'var(--emerald-dark)', marginBottom: '2px' }}>
                {item.count}
              </div>

              <div style={{ fontSize: '10px', color: 'var(--text-muted)', lineHeight: '1.3' }}>
                {item.desc}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
