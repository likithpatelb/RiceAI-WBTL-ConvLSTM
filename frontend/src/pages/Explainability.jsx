import React from 'react';
import { 
  HelpCircle, 
  TrendingUp, 
  TrendingDown, 
  Sparkles, 
  Layers, 
  Cpu, 
  CheckCircle2, 
  Info,
  Calendar
} from 'lucide-react';
import PipelineBanner from '../components/PipelineBanner';

export default function Explainability({ lastPrediction, setActivePage }) {
  const shapData = lastPrediction?.shap_explanation;
  const predictedYield = lastPrediction?.predicted_yield_kg_per_ha;
  const district = lastPrediction?.district || 'Madurai';
  const year = lastPrediction?.year || 2026;
  const season = lastPrediction?.season || 'Kharif';

  const positiveContributors = shapData?.top_positive_contributors || [];
  const negativeContributors = shapData?.top_negative_contributors || [];
  const allContributions = shapData?.all_contributions || [];
  const baseValue = shapData?.base_value_kg_per_ha || 2850.0;

  return (
    <div style={{ maxWidth: '1280px', margin: '0 auto', padding: '32px 24px' }}>
      {/* Header */}
      <div style={{ marginBottom: '24px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
          <span className="badge badge-rose">SHapley Additive exPlanations (SHAP)</span>
          <span className="badge badge-emerald">KernelExplainer Instance Attribution</span>
        </div>
        <h1 style={{ fontSize: '28px', fontWeight: 800, color: '#ffffff', letterSpacing: '-0.02em' }}>
          Prediction Explainability & Marginal Feature Attribution
        </h1>
        <p style={{ fontSize: '14px', color: 'var(--text-muted)', marginTop: '4px' }}>
          SHAP explains how the selected features influenced <em>this specific prediction</em> relative to baseline expectation.
        </p>
      </div>

      <PipelineBanner />

      {/* Conceptual Distinction Banner */}
      <div className="glass-card" style={{ padding: '20px 24px', marginBottom: '28px', borderColor: 'rgba(6, 182, 212, 0.3)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '10px' }}>
          <Info style={{ width: '18px', height: '18px', color: 'var(--cyan-accent)' }} />
          <h4 style={{ fontSize: '15px', fontWeight: 700, color: '#ffffff' }}>
            Conceptual Separation: BSOA (Training) vs SHAP (Deployment)
          </h4>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '16px', fontSize: '12px', color: 'var(--text-muted)', lineHeight: 1.5 }}>
          <div style={{ background: 'rgba(255, 255, 255, 0.02)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
            <strong style={{ color: '#fbbf24' }}>SA-BSOA (Global Dimensionality Reduction):</strong>
            <p style={{ marginTop: '4px' }}>
              Answers: <em>"Which features should the model be trained on?"</em> Discovered 11 features during model development and discarded 48 redundant features across the entire 2006–2014 dataset.
            </p>
          </div>
          <div style={{ background: 'rgba(255, 255, 255, 0.02)', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
            <strong style={{ color: '#fb7185' }}>SHAP (Local Prediction Attribution):</strong>
            <p style={{ marginTop: '4px' }}>
              Answers: <em>"Why did the model predict {predictedYield ? `${predictedYield} kg/ha` : 'this yield'} for {district}?"</em> Computes the exact positive and negative contribution of each feature for this specific query.
            </p>
          </div>
        </div>
      </div>

      {!lastPrediction ? (
        <div className="glass-card" style={{
          padding: '60px 24px',
          textAlign: 'center',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center'
        }}>
          <HelpCircle style={{ width: '48px', height: '48px', color: 'var(--emerald-primary)', opacity: 0.4, marginBottom: '16px' }} />
          <h3 style={{ fontSize: '18px', fontWeight: 700, color: '#ffffff', marginBottom: '6px' }}>
            No Active Prediction Selected
          </h3>
          <p style={{ fontSize: '13px', color: 'var(--text-muted)', maxWidth: '380px', marginBottom: '20px' }}>
            Execute a yield prediction first to generate instance-specific SHAP attribution values using the trained ConvLSTM engine.
          </p>
          <button 
            onClick={() => setActivePage('predict')}
            className="btn-primary"
          >
            <Sparkles style={{ width: '16px', height: '16px' }} />
            Go to Predict Yield
          </button>
        </div>
      ) : (
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.3fr) minmax(0, 0.9fr)', gap: '24px', alignItems: 'start' }}>
          {/* Left Column: Horizontal SHAP Waterfall / Bar Chart */}
          <div className="glass-card" style={{ padding: '28px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px' }}>
              <div>
                <h3 style={{ fontSize: '17px', fontWeight: 700, color: '#ffffff' }}>
                  SHAP Feature Contributions ({district}, {year})
                </h3>
                <p style={{ fontSize: '12px', color: 'var(--text-dim)' }}>
                  Baseline Expectation: <strong>{baseValue} kg/ha</strong> → Predicted: <strong>{predictedYield} kg/ha</strong>
                </p>
              </div>
              <span className="badge badge-emerald">Authentic SHAP</span>
            </div>

            {/* Custom Horizontal Bar Plot for SHAP Contributions */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginTop: '16px' }}>
              {allContributions.map((item, idx) => {
                const isPos = item.shap_value >= 0;
                // Normalize bar length (e.g. max 120 kg/ha)
                const barWidth = Math.min(100, (Math.abs(item.shap_value) / 120) * 100);

                return (
                  <div key={idx} style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px' }}>
                      <span style={{ fontWeight: 600, color: isPos ? '#34d399' : '#f87171' }}>
                        {isPos ? `+ ${item.feature}` : `- ${item.feature}`}
                      </span>
                      <span className="font-mono" style={{ color: isPos ? '#34d399' : '#f87171', fontWeight: 700 }}>
                        {isPos ? `+${item.shap_value.toFixed(2)}` : `${item.shap_value.toFixed(2)}`} kg/ha
                      </span>
                    </div>
                    <div style={{ width: '100%', height: '8px', background: 'rgba(255, 255, 255, 0.03)', borderRadius: '4px', overflow: 'hidden' }}>
                      <div style={{
                        width: `${Math.max(4, barWidth)}%`,
                        height: '100%',
                        background: isPos ? 'linear-gradient(90deg, #059669 0%, #10b981 100%)' : 'linear-gradient(90deg, #e11d48 0%, #f43f5e 100%)',
                        borderRadius: '4px'
                      }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Right Column: Positive & Negative Breakdown Cards */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
            {/* Top Positive Contributors */}
            <div className="glass-card" style={{ padding: '22px', borderColor: 'rgba(16, 185, 129, 0.3)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '14px' }}>
                <TrendingUp style={{ width: '18px', height: '18px', color: 'var(--emerald-primary)' }} />
                <h4 style={{ fontSize: '15px', fontWeight: 700, color: '#34d399' }}>
                  Top Positive Contributors
                </h4>
              </div>

              {positiveContributors.length === 0 ? (
                <div style={{ fontSize: '12px', color: 'var(--text-dim)' }}>No positive drivers identified.</div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  {positiveContributors.map((c, idx) => (
                    <div key={idx} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', padding: '8px 12px', borderRadius: '8px', background: 'rgba(16, 185, 129, 0.06)', border: '1px solid rgba(16, 185, 129, 0.15)' }}>
                      <span style={{ color: '#ffffff', fontWeight: 600 }}>{c.feature}</span>
                      <span style={{ color: '#34d399', fontWeight: 700 }}>+{c.shap_value.toFixed(2)} kg/ha</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Top Negative Contributors */}
            <div className="glass-card" style={{ padding: '22px', borderColor: 'rgba(244, 63, 94, 0.3)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '14px' }}>
                <TrendingDown style={{ width: '18px', height: '18px', color: 'var(--rose-accent)' }} />
                <h4 style={{ fontSize: '15px', fontWeight: 700, color: '#fb7185' }}>
                  Top Negative Contributors
                </h4>
              </div>

              {negativeContributors.length === 0 ? (
                <div style={{ fontSize: '12px', color: 'var(--text-dim)' }}>No negative drivers identified.</div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  {negativeContributors.map((c, idx) => (
                    <div key={idx} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', padding: '8px 12px', borderRadius: '8px', background: 'rgba(244, 63, 94, 0.06)', border: '1px solid rgba(244, 63, 94, 0.15)' }}>
                      <span style={{ color: '#ffffff', fontWeight: 600 }}>{c.feature}</span>
                      <span style={{ color: '#fb7185', fontWeight: 700 }}>{c.shap_value.toFixed(2)} kg/ha</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Summary Narrative */}
            <div className="glass-card" style={{ padding: '20px' }}>
              <h4 style={{ fontSize: '13px', fontWeight: 700, color: '#f8fafc', marginBottom: '6px' }}>
                Attribution Summary Narrative
              </h4>
              <p style={{ fontSize: '12px', color: 'var(--text-muted)', lineHeight: 1.5 }}>
                {shapData?.summary_explanation || 'SHAP computed the marginal attribution of each active BSOA feature over the multi-season temporal sequence.'}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
