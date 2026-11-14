import React, { useState, useEffect } from 'react';
import { 
  Filter, 
  CheckCircle2, 
  XCircle, 
  Cpu, 
  TrendingDown, 
  HelpCircle, 
  Layers, 
  Activity,
  ShieldAlert,
  Search,
  SlidersHorizontal
} from 'lucide-react';
import PipelineBanner from '../components/PipelineBanner';

export default function BsoaSelection({ bsoaData }) {
  const [activeTab, setActiveTab] = useState('all'); // 'all', 'selected', 'rejected'
  const [searchFilter, setSearchFilter] = useState('');

  const selectedCount = bsoaData?.selected_feature_count || 11;
  const totalCount = bsoaData?.total_candidate_features || 59;
  const rejectedCount = bsoaData?.rejected_feature_count || (totalCount - selectedCount);
  const selectionRate = bsoaData?.selection_rate_percent || 18.64;
  const convergence = bsoaData?.convergence_history || [];
  const featureTable = bsoaData?.feature_table || [];

  const filteredFeatures = featureTable.filter(f => {
    const matchesSearch = f.name.toLowerCase().includes(searchFilter.toLowerCase()) || 
                          f.category.toLowerCase().includes(searchFilter.toLowerCase());
    if (activeTab === 'selected') return matchesSearch && f.selected;
    if (activeTab === 'rejected') return matchesSearch && !f.selected;
    return matchesSearch;
  });

  return (
    <div style={{ maxWidth: '1280px', margin: '0 auto', padding: '32px 24px' }}>
      {/* Header */}
      <div style={{ marginBottom: '24px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
          <span className="badge badge-amber">Self-Adaptive Salamander Optimization (SA-BSOA)</span>
          <span className="badge badge-emerald">5-Fold GroupKFold Validated</span>
        </div>
        <h1 style={{ fontSize: '28px', fontWeight: 800, color: '#ffffff', letterSpacing: '-0.02em' }}>
          BSOA Dimensionality & Feature Selection Discovery
        </h1>
        <p style={{ fontSize: '14px', color: 'var(--text-muted)', marginTop: '4px' }}>
          Dynamically discovers the optimal candidate subset from the training phase. Eliminates collinear and noisy variables to improve model generalization on regional crop yield datasets.
        </p>
      </div>

      <PipelineBanner selectedCount={selectedCount} totalCount={totalCount} />

      {/* Summary KPI Cards */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
        gap: '18px',
        marginBottom: '28px'
      }}>
        <div className="glass-card" style={{ padding: '20px 22px' }}>
          <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '8px' }}>
            Original Candidate Features
          </div>
          <div style={{ fontSize: '32px', fontWeight: 800, color: '#ffffff' }}>
            {totalCount}
          </div>
          <div style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '4px' }}>
            All Dummy-Encoded Inputs
          </div>
        </div>

        <div className="glass-card" style={{ padding: '20px 22px', borderColor: 'rgba(16, 185, 129, 0.4)' }}>
          <div style={{ fontSize: '12px', fontWeight: 600, color: '#34d399', marginBottom: '8px' }}>
            Selected Feature Count
          </div>
          <div style={{ fontSize: '32px', fontWeight: 800, color: '#34d399' }}>
            {selectedCount}
          </div>
          <div style={{ fontSize: '11px', color: '#a7f3d0', marginTop: '4px' }}>
            Optimal BSOA Binary Mask
          </div>
        </div>

        <div className="glass-card" style={{ padding: '20px 22px' }}>
          <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '8px' }}>
            Selection Rate
          </div>
          <div style={{ fontSize: '32px', fontWeight: 800, color: '#38bdf8' }}>
            {selectionRate}%
          </div>
          <div style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '4px' }}>
            {rejectedCount} Redundant Features Excluded
          </div>
        </div>

        <div className="glass-card" style={{ padding: '20px 22px' }}>
          <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '8px' }}>
            Best Population Fitness
          </div>
          <div style={{ fontSize: '32px', fontWeight: 800, color: '#fbbf24' }}>
            0.0229
          </div>
          <div style={{ fontSize: '11px', color: 'var(--text-dim)', marginTop: '4px' }}>
            Initial: 0.0465 (25 Iterations)
          </div>
        </div>
      </div>

      {/* Two Column Section: Convergence Graph & Why BSOA Selected These Features */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(460px, 1fr))', gap: '24px', marginBottom: '32px' }}>
        {/* Convergence Chart */}
        <div className="glass-card" style={{ padding: '26px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '18px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <TrendingDown style={{ width: '20px', height: '20px', color: 'var(--amber-accent)' }} />
              <h3 style={{ fontSize: '17px', fontWeight: 700, color: '#ffffff' }}>
                SA-BSOA Optimization Convergence
              </h3>
            </div>
            <span className="badge badge-amber">25 Iterations</span>
          </div>

          <p style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '16px' }}>
            Fitness objective across iterations combining 5-Fold GroupKFold RMSE (90%) and feature ratio (10%):
          </p>

          {/* SVG Convergence Curve */}
          <div style={{ width: '100%', height: '220px', background: 'rgba(10, 18, 14, 0.6)', borderRadius: '12px', padding: '16px', border: '1px solid var(--border-subtle)', position: 'relative' }}>
            <svg viewBox="0 0 500 180" style={{ width: '100%', height: '100%', overflow: 'visible' }}>
              {/* Grid Lines */}
              <line x1="40" y1="20" x2="480" y2="20" stroke="rgba(255,255,255,0.05)" strokeDasharray="4" />
              <line x1="40" y1="70" x2="480" y2="70" stroke="rgba(255,255,255,0.05)" strokeDasharray="4" />
              <line x1="40" y1="120" x2="480" y2="120" stroke="rgba(255,255,255,0.05)" strokeDasharray="4" />
              <line x1="40" y1="160" x2="480" y2="160" stroke="rgba(255,255,255,0.15)" />

              {/* Y Axis Labels */}
              <text x="5" y="24" fill="#64748b" fontSize="10">0.050</text>
              <text x="5" y="74" fill="#64748b" fontSize="10">0.035</text>
              <text x="5" y="124" fill="#64748b" fontSize="10">0.025</text>
              <text x="5" y="164" fill="#64748b" fontSize="10">0.020</text>

              {/* Convergence Line */}
              {convergence.length > 1 && (
                <polyline
                  fill="none"
                  stroke="#fbbf24"
                  strokeWidth="3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  points={convergence.map((pt, idx) => {
                    const x = 40 + (idx / 25) * 440;
                    // map fitness 0.050 -> 20, 0.020 -> 160
                    const y = 20 + ((0.050 - pt.fitness) / (0.050 - 0.020)) * 140;
                    return `${x},${y}`;
                  }).join(' ')}
                />
              )}

              {/* Points */}
              {convergence.map((pt, idx) => {
                const x = 40 + (idx / 25) * 440;
                const y = 20 + ((0.050 - pt.fitness) / (0.050 - 0.020)) * 140;
                return (
                  <circle
                    key={idx}
                    cx={x}
                    cy={y}
                    r={idx === 0 || idx === 25 ? 5 : 3}
                    fill={idx === 25 ? '#34d399' : '#fbbf24'}
                    stroke="#0a0f0d"
                    strokeWidth="1.5"
                  />
                );
              })}
            </svg>
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: 'var(--text-dim)', marginTop: '8px', padding: '0 8px' }}>
            <span>Iteration 0 (Fitness: 0.0465)</span>
            <span>Iteration 16–25 (Converged: 0.0229)</span>
          </div>
        </div>

        {/* Why BSOA Selected These Features */}
        <div className="glass-card" style={{ padding: '26px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '18px' }}>
            <HelpCircle style={{ width: '20px', height: '20px', color: 'var(--emerald-primary)' }} />
            <h3 style={{ fontSize: '17px', fontWeight: 700, color: '#ffffff' }}>
              Why did BSOA select these {selectedCount} features?
            </h3>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', fontSize: '13px', color: 'var(--text-muted)', lineHeight: 1.55 }}>
            <p>
              <strong>1. Multi-Objective Fitness Optimization:</strong> SA-BSOA minimizes a composite objective combining normalized 5-fold cross-validated prediction error ($90\%$) with feature subset ratio ($10\%$). The optimal solution achieved the global minimum fitness score of <span className="font-mono" style={{ color: '#fbbf24' }}>0.0229</span>.
            </p>
            <p>
              <strong>2. Elimination of Collinear & Redundant Bands:</strong> While 28 summary statistics were derived from optical/radar imagery, the algorithm determined that retaining <span style={{ color: '#34d399' }}>EVI_max</span> alongside the raw 2D spatial patches in the ConvLSTM branch was optimal, discarding 27 collinear satellite metrics.
            </p>
            <p>
              <strong>3. Preservation of Spatial & Soil Baselines:</strong> The optimization retained specific regional district one-hot columns (Madurai, Dindigul, Nilgiris, Tirunelveli) and categorical soil boundaries, providing localized baseline anchors for the tabular LSTM branch.
            </p>
            <p style={{ fontSize: '11px', color: 'var(--text-dim)', borderTop: '1px solid var(--border-subtle)', paddingTop: '10px' }}>
              <em>Note:</em> Features were selected purely on empirical cross-validation fitness under the defined objective rather than subjective heuristic weights.
            </p>
          </div>
        </div>
      </div>

      {/* Feature Explorer Table */}
      <div className="glass-card" style={{ padding: '26px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '14px', marginBottom: '20px' }}>
          <div>
            <h3 style={{ fontSize: '17px', fontWeight: 700, color: '#ffffff' }}>
              Candidate Feature Space Audit ({totalCount} Variables)
            </h3>
            <p style={{ fontSize: '12px', color: 'var(--text-dim)' }}>
              Complete breakdown of selected vs rejected variables discovered by the SA-BSOA optimizer.
            </p>
          </div>

          <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
            <div style={{ display: 'flex', background: 'rgba(255, 255, 255, 0.03)', borderRadius: '10px', padding: '3px', border: '1px solid var(--border-subtle)' }}>
              <button
                onClick={() => setActiveTab('all')}
                style={{
                  padding: '5px 12px',
                  borderRadius: '7px',
                  border: 'none',
                  background: activeTab === 'all' ? 'rgba(255, 255, 255, 0.1)' : 'transparent',
                  color: activeTab === 'all' ? '#ffffff' : 'var(--text-muted)',
                  fontSize: '12px',
                  fontWeight: 600,
                  cursor: 'pointer'
                }}
              >
                All ({totalCount})
              </button>
              <button
                onClick={() => setActiveTab('selected')}
                style={{
                  padding: '5px 12px',
                  borderRadius: '7px',
                  border: 'none',
                  background: activeTab === 'selected' ? 'rgba(16, 185, 129, 0.2)' : 'transparent',
                  color: activeTab === 'selected' ? '#34d399' : 'var(--text-muted)',
                  fontSize: '12px',
                  fontWeight: 600,
                  cursor: 'pointer'
                }}
              >
                Selected ({selectedCount})
              </button>
              <button
                onClick={() => setActiveTab('rejected')}
                style={{
                  padding: '5px 12px',
                  borderRadius: '7px',
                  border: 'none',
                  background: activeTab === 'rejected' ? 'rgba(244, 63, 94, 0.2)' : 'transparent',
                  color: activeTab === 'rejected' ? '#fb7185' : 'var(--text-muted)',
                  fontSize: '12px',
                  fontWeight: 600,
                  cursor: 'pointer'
                }}
              >
                Rejected ({rejectedCount})
              </button>
            </div>

            <div style={{ position: 'relative' }}>
              <Search style={{ width: '14px', height: '14px', color: 'var(--text-dim)', position: 'absolute', left: '10px', top: '10px' }} />
              <input
                type="text"
                placeholder="Search features..."
                value={searchFilter}
                onChange={(e) => setSearchFilter(e.target.value)}
                className="form-input"
                style={{ paddingLeft: '30px', padding: '6px 12px 6px 30px', fontSize: '12px', width: '180px' }}
              />
            </div>
          </div>
        </div>

        {/* Feature List Table */}
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px', textAlign: 'left' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-dim)' }}>
                <th style={{ padding: '10px 14px' }}>Feature Name</th>
                <th style={{ padding: '10px 14px' }}>Category</th>
                <th style={{ padding: '10px 14px' }}>Status</th>
                <th style={{ padding: '10px 14px' }}>Optimization Rationale</th>
              </tr>
            </thead>
            <tbody>
              {filteredFeatures.map((f, idx) => (
                <tr key={idx} style={{ borderBottom: '1px solid rgba(255, 255, 255, 0.02)' }}>
                  <td style={{ padding: '10px 14px', fontWeight: 700, color: f.selected ? '#34d399' : '#f8fafc' }}>
                    {f.name}
                  </td>
                  <td style={{ padding: '10px 14px', color: 'var(--text-muted)' }}>
                    {f.category}
                  </td>
                  <td style={{ padding: '10px 14px' }}>
                    {f.selected ? (
                      <span className="badge badge-emerald">✓ Selected</span>
                    ) : (
                      <span className="badge badge-muted">○ Rejected</span>
                    )}
                  </td>
                  <td style={{ padding: '10px 14px', color: f.selected ? '#e2e8f0' : 'var(--text-dim)', fontSize: '11px' }}>
                    {f.reason}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
