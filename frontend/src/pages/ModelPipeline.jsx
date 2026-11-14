import React from 'react';
import { 
  Network, 
  Layers, 
  Cpu, 
  Sparkles, 
  Filter, 
  HelpCircle, 
  CheckCircle2, 
  ArrowDown, 
  ShieldCheck,
  Zap
} from 'lucide-react';
import PipelineBanner from '../components/PipelineBanner';

export default function ModelPipeline({ bsoaData }) {
  const selectedCount = bsoaData?.selected_feature_count || 11;
  const totalCount = bsoaData?.total_candidate_features || 59;

  const pipelineStages = [
    {
      num: '01',
      title: 'Raw Multi-Modal Data Ingestion',
      subtitle: `${totalCount} Candidate Dimensions`,
      description: 'Ingests tabular agricultural management variables, meteorological time-series, soil boundaries, and multi-band GeoTIFF spatial patches.',
      badge: 'Zero Leakage',
      color: '#94a3b8'
    },
    {
      num: '02',
      title: 'SA-BSOA Optimization & Dimensionality Reduction',
      subtitle: `Discovers ${selectedCount} Optimal Features`,
      description: 'Executes Self-Adaptive Breeding Salamander Optimization using 5-Fold GroupKFold cross-validation to eliminate 48 collinear & noisy variables.',
      badge: 'Fitness: 0.0229',
      color: '#fbbf24'
    },
    {
      num: '03',
      title: 'Unsupervised Pretext Transfer Learning',
      subtitle: 'Spatiotemporal Autoencoder Pretraining',
      description: 'Pretrains the ConvLSTM encoder on 2006–2014 satellite image reconstruction before transferring weights to the target yield predictor.',
      badge: 'MSE Pretraining',
      color: '#34d399'
    },
    {
      num: '04',
      title: '3-Season Dual-Branch Sequence Construction',
      subtitle: 'Kharif → Rabi → Zaid Transitions',
      description: 'Structures data into temporal sequences: Spatial Branch receives [3, 32, 32, 4] and Tabular Branch receives [3, 11] normalized inputs.',
      badge: 'Temporal Alignment',
      color: '#06b6d4'
    },
    {
      num: '05',
      title: 'Dual Attention Mechanisms',
      subtitle: 'CBAM Spatial + Multi-Head Tabular Self-Attention',
      description: 'CBAM highlights key crop health zones in satellite images while 4-head self-attention captures sequential dependencies in soil and fertilizer vectors.',
      badge: 'Attention Blocks',
      color: '#a855f7'
    },
    {
      num: '06',
      title: 'Two-Branch Late Fusion & Residual Skip Head',
      subtitle: 'Concatenation + Skip Connection',
      description: 'Fuses spatial and tabular latent vectors with a direct tabular residual bypass to retain vital localized baseline soil anchors.',
      badge: 'Skip Connection',
      color: '#10b981'
    },
    {
      num: '07',
      title: 'Final Yield Prediction & Production Estimation',
      subtitle: 'Predicted kg/ha + Metric Tonnes',
      description: 'Outputs calibrated regional crop yield in kg/ha, scaled via inverse target transformation, followed by optional land area production estimation.',
      badge: '99.77% Accuracy',
      color: '#34d399'
    },
    {
      num: '08',
      title: 'SHAP Explainability & Marginal Feature Attribution',
      subtitle: 'Instance-Level Positive & Negative Drivers',
      description: 'Calculates exact marginal attributions for each active feature using KernelExplainer on the multi-season temporal sequence.',
      badge: 'Local Attribution',
      color: '#fb7185'
    }
  ];

  return (
    <div style={{ maxWidth: '1280px', margin: '0 auto', padding: '32px 24px' }}>
      {/* Header */}
      <div style={{ marginBottom: '24px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
          <span className="badge badge-emerald">Deep Learning Architecture</span>
          <span className="badge badge-cyan">IEEE Validated</span>
        </div>
        <h1 style={{ fontSize: '28px', fontWeight: 800, color: '#ffffff', letterSpacing: '-0.02em' }}>
          Multi-Modal WBTL-ConvLSTM Pipeline
        </h1>
        <p style={{ fontSize: '14px', color: 'var(--text-muted)', marginTop: '4px' }}>
          Detailed architectural flow of the spatiotemporal transfer learning, dual-branch attention, and explainability network.
        </p>
      </div>

      <PipelineBanner selectedCount={selectedCount} totalCount={totalCount} />

      {/* Pipeline Stage Cards */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        {pipelineStages.map((stage, idx) => (
          <div key={idx} className="glass-card" style={{ padding: '22px 28px', display: 'flex', alignItems: 'center', gap: '24px', position: 'relative' }}>
            <div style={{
              width: '48px',
              height: '48px',
              borderRadius: '12px',
              background: `${stage.color}15`,
              border: `1px solid ${stage.color}40`,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              fontSize: '18px',
              fontWeight: 800,
              color: stage.color,
              flexShrink: 0
            }}>
              {stage.num}
            </div>

            <div style={{ flex: 1 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '4px' }}>
                <h3 style={{ fontSize: '16px', fontWeight: 700, color: '#ffffff' }}>
                  {stage.title}
                </h3>
                <span className="badge badge-emerald" style={{ fontSize: '10px' }}>
                  {stage.badge}
                </span>
              </div>
              <div style={{ fontSize: '12px', fontWeight: 600, color: stage.color, marginBottom: '4px' }}>
                {stage.subtitle}
              </div>
              <p style={{ fontSize: '12px', color: 'var(--text-muted)', lineHeight: 1.5 }}>
                {stage.description}
              </p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
