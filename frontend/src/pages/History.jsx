import API_BASE_URL from '../api';
import React, { useState, useEffect } from 'react';
import { 
  Search, 
  Trash2, 
  X, 
  Sparkles,
  Database
} from 'lucide-react';

export default function History({ setActivePage, setLastPrediction }) {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedDistrict, setSelectedDistrict] = useState('all');
  const [selectedRecord, setSelectedRecord] = useState(null);
  const [viewMode, setViewMode] = useState('table'); // 'table' or 'grid'

  const districts = [
    'all', 'Dindigul', 'Kanyakumari', 'Madurai', 'Ramanathapuram', 
    'Sivagangai', 'The Nilgiris', 'Theni', 'Thoothukudi', 
    'Tirunelveli', 'Virudhunagar'
  ];

  const fetchHistory = async () => {
    setLoading(true);
    try {
      let url = `${API_BASE_URL}/api/history?limit=100`;
      if (selectedDistrict !== 'all') url += `&district=${selectedDistrict}`;
      if (searchTerm) url += `&search=${searchTerm}`;

      const res = await fetch(url);
      if (res.ok) {
        const data = await res.json();
        setHistory(Array.isArray(data) ? data : []);
      }
    } catch (err) {
      console.error('Error fetching history:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, [selectedDistrict, searchTerm]);

  const handleDelete = async (id, e) => {
    e.stopPropagation();
    if (!window.confirm('Delete this prediction record from history?')) return;
    try {
      const res = await fetch(`${API_BASE_URL}/api/history/${id}`, { method: 'DELETE' });
      if (res.ok) {
        setHistory(prev => prev.filter(item => item.id !== id));
        if (selectedRecord && selectedRecord.id === id) {
          setSelectedRecord(null);
        }
      }
    } catch (err) {
      alert('Error deleting prediction record.');
    }
  };

  return (
    <div className="container-xl animate-fade-in">
      {/* Page Title & CTA */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px', flexWrap: 'wrap', gap: '14px' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
            <span className="badge badge-emerald">Audit & Persistence Trail</span>
            <span className="badge badge-cyan">SQLite Database</span>
          </div>
          <h1 style={{ fontSize: '26px', fontWeight: 800, color: 'var(--forest-primary)', letterSpacing: '-0.02em' }}>
            Prediction History & Audit Log
          </h1>
          <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            Saved multi-modal yield forecasts with full audit logs, BSOA masks, and historical SHAP feature attributions.
          </p>
        </div>

        <button 
          onClick={() => setActivePage('predict')}
          className="btn btn-primary"
          style={{ fontSize: '13px', padding: '9px 18px' }}
        >
          <Sparkles style={{ width: '15px', height: '15px' }} />
          New Prediction
        </button>
      </div>

      {/* Filter and Search Bar */}
      <div style={{ display: 'flex', gap: '12px', marginBottom: '18px', flexWrap: 'wrap', alignItems: 'center' }}>
        <div style={{ position: 'relative', flex: 1, minWidth: '240px' }}>
          <Search style={{ position: 'absolute', left: '12px', top: '10px', width: '15px', height: '15px', color: 'var(--text-muted)' }} />
          <input
            type="text"
            placeholder="Search by district, season, soil type..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="form-input"
            style={{ paddingLeft: '36px', fontSize: '13px' }}
          />
        </div>

        <div style={{ minWidth: '180px' }}>
          <select
            value={selectedDistrict}
            onChange={(e) => setSelectedDistrict(e.target.value)}
            className="form-input"
            style={{ fontSize: '13px' }}
          >
            {districts.map(d => (
              <option key={d} value={d}>
                {d === 'all' ? 'All Tamil Nadu Districts' : d}
              </option>
            ))}
          </select>
        </div>

        <div style={{ display: 'flex', gap: '2px', background: '#f1f5f9', padding: '3px', borderRadius: '6px', border: '1px solid var(--border-subtle)' }}>
          <button
            onClick={() => setViewMode('table')}
            style={{
              padding: '5px 11px',
              borderRadius: '5px',
              border: 'none',
              background: viewMode === 'table' ? '#ffffff' : 'transparent',
              color: viewMode === 'table' ? 'var(--forest-primary)' : 'var(--text-muted)',
              fontSize: '12px',
              fontWeight: 600,
              cursor: 'pointer',
              boxShadow: viewMode === 'table' ? '0 1px 2px rgba(0,0,0,0.06)' : 'none'
            }}
          >
            Table
          </button>
          <button
            onClick={() => setViewMode('grid')}
            style={{
              padding: '5px 11px',
              borderRadius: '5px',
              border: 'none',
              background: viewMode === 'grid' ? '#ffffff' : 'transparent',
              color: viewMode === 'grid' ? 'var(--forest-primary)' : 'var(--text-muted)',
              fontSize: '12px',
              fontWeight: 600,
              cursor: 'pointer',
              boxShadow: viewMode === 'grid' ? '0 1px 2px rgba(0,0,0,0.06)' : 'none'
            }}
          >
            Cards
          </button>
        </div>
      </div>

      {/* History Views */}
      {loading ? (
        <div style={{ textAlign: 'center', padding: '50px', color: 'var(--text-muted)', fontSize: '13px' }}>
          Loading prediction history records...
        </div>
      ) : history.length === 0 ? (
        <div className="card" style={{ padding: '50px', textAlign: 'center' }}>
          <Database style={{ width: '36px', height: '36px', color: 'var(--forest-primary)', opacity: 0.4, margin: '0 auto 10px' }} />
          <h3 style={{ fontSize: '15px', color: 'var(--text-primary)', marginBottom: '4px' }}>No Saved Predictions Found</h3>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Execute a yield prediction on the Predict Yield page to generate your first audit record.</p>
        </div>
      ) : viewMode === 'table' ? (
        <div className="data-table-container">
          <table className="data-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>District</th>
                <th>Season & Year</th>
                <th>Soil Type</th>
                <th>Predicted Yield</th>
                <th>Production</th>
                <th>Satellite Input</th>
                <th>Date</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {history.map((record) => {
                const isImage = ['Dataset Image', 'upload', 'manual', 'Manual GeoTIFF', 'GeoTIFF'].includes(record.satellite_mode);
                return (
                  <tr key={record.id} onClick={(e) => { e.stopPropagation(); setSelectedRecord(record); }} style={{ cursor: 'pointer' }}>
                    <td className="font-mono" style={{ fontWeight: 700, color: 'var(--forest-primary)' }}>
                      #{String(record.id).padStart(3, '0')}
                    </td>
                    <td style={{ fontWeight: 700, color: 'var(--text-primary)' }}>
                      {record.district}
                    </td>
                    <td style={{ color: 'var(--text-secondary)' }}>
                      {record.season} {record.year}
                    </td>
                    <td style={{ color: 'var(--text-muted)' }}>
                      {record.soil_type}
                    </td>
                    <td className="font-mono" style={{ fontWeight: 800, color: 'var(--emerald-dark)' }}>
                      {record.predicted_yield.toLocaleString()} <span style={{ fontSize: '11px', fontWeight: 400 }}>kg/ha</span>
                    </td>
                    <td className="font-mono" style={{ color: 'var(--cyan-light)' }}>
                      {record.estimated_production ? `${record.estimated_production} MT` : '—'}
                    </td>
                    <td>
                      <span className={`badge ${isImage ? 'badge-cyan' : 'badge-neutral'}`} style={{ fontSize: '9px' }}>
                        {isImage ? 'GeoTIFF Image' : 'GEE Auto'}
                      </span>
                    </td>
                    <td style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                      {new Date(record.timestamp).toLocaleDateString()}
                    </td>
                    <td onClick={(e) => e.stopPropagation()}>
                      <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
                        <button
                          onClick={(e) => { e.stopPropagation(); setSelectedRecord(record); }}
                          className="btn btn-secondary"
                          style={{ fontSize: '11px', padding: '3px 8px' }}
                        >
                          Details
                        </button>
                        <button
                          onClick={(e) => handleDelete(record.id, e)}
                          style={{
                            background: 'transparent',
                            border: 'none',
                            color: 'var(--rose-primary)',
                            cursor: 'pointer',
                            padding: '4px',
                            borderRadius: '4px'
                          }}
                          title="Delete record"
                        >
                          <Trash2 style={{ width: '14px', height: '14px' }} />
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        /* Grid Card View */
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))', gap: '14px' }}>
          {history.map((record) => {
            const isImage = ['Dataset Image', 'upload', 'manual', 'Manual GeoTIFF', 'GeoTIFF'].includes(record.satellite_mode);
            return (
              <div 
                key={record.id} 
                className="card card-hover"
                style={{
                  cursor: 'pointer',
                  border: selectedRecord?.id === record.id ? '1px solid var(--forest-primary)' : '1px solid var(--border-subtle)'
                }}
                onClick={(e) => { e.stopPropagation(); setSelectedRecord(record); }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <span className="badge badge-emerald" style={{ fontSize: '10px' }}>
                      Record #{String(record.id).padStart(3, '0')}
                    </span>
                    <span className={isImage ? "badge badge-cyan" : "badge badge-neutral"} style={{ fontSize: '9px' }}>
                      {isImage ? 'GeoTIFF' : 'GEE Auto'}
                    </span>
                  </div>
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    {new Date(record.timestamp).toLocaleDateString()}
                  </span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '12px' }}>
                  <div>
                    <h3 style={{ fontSize: '17px', fontWeight: 800, color: 'var(--text-primary)' }}>
                      {record.district}
                    </h3>
                    <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '1px' }}>
                      {record.season} {record.year} • {record.soil_type}
                    </div>
                  </div>

                  <div style={{ textAlign: 'right' }}>
                    <div className="font-mono" style={{ fontSize: '18px', fontWeight: 800, color: 'var(--emerald-dark)' }}>
                      {record.predicted_yield.toLocaleString()} <span style={{ fontSize: '11px', fontWeight: 500 }}>kg/ha</span>
                    </div>
                    {record.estimated_production && (
                      <div className="font-mono" style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '1px' }}>
                        {record.estimated_production} MT ({record.land_area} ha)
                      </div>
                    )}
                  </div>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderTop: '1px solid var(--border-subtle)', paddingTop: '10px' }}>
                  <span className="badge badge-amber" style={{ fontSize: '10px' }}>
                    BSOA: {record.selected_feature_count} of {record.total_feature_count} features
                  </span>

                  <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
                    <button
                      onClick={(e) => handleDelete(record.id, e)}
                      style={{
                        background: 'transparent',
                        border: 'none',
                        color: 'var(--rose-primary)',
                        cursor: 'pointer',
                        padding: '4px',
                        borderRadius: '4px'
                      }}
                      title="Delete record"
                    >
                      <Trash2 style={{ width: '14px', height: '14px' }} />
                    </button>

                    <button
                      onClick={(e) => { e.stopPropagation(); setSelectedRecord(record); }}
                      className="btn btn-secondary"
                      style={{ fontSize: '11px', padding: '3px 8px' }}
                    >
                      Details
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* History Details Modal */}
      {selectedRecord && (
        <div style={{
          position: 'fixed',
          top: 0,
          left: 0,
          right: 0,
          bottom: 0,
          background: 'rgba(0, 0, 0, 0.45)',
          backdropFilter: 'blur(6px)',
          WebkitBackdropFilter: 'blur(6px)',
          zIndex: 99999,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          padding: '20px'
        }}>
          <div style={{
            maxWidth: '680px',
            width: '100%',
            maxHeight: '90vh',
            overflowY: 'auto',
            padding: '24px',
            background: '#ffffff',
            color: '#111827',
            border: '2px solid #0f766e',
            borderRadius: '12px',
            position: 'relative',
            zIndex: 100000,
            boxShadow: '0 25px 60px rgba(0,0,0,0.35)',
            opacity: 1,
            visibility: 'visible'
          }}>
            <button
              onClick={() => setSelectedRecord(null)}
              style={{
                position: 'absolute',
                top: '18px',
                right: '18px',
                background: '#f1f5f9',
                border: '1px solid var(--border-subtle)',
                borderRadius: '6px',
                color: 'var(--text-primary)',
                padding: '5px',
                cursor: 'pointer'
              }}
            >
              <X style={{ width: '16px', height: '16px' }} />
            </button>

            {/* Modal Header */}
            <div style={{ marginBottom: '18px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px' }}>
                <span className="badge badge-emerald">Audit Record #{String(selectedRecord.id).padStart(3, '0')}</span>
                <span className="badge badge-cyan">{['Dataset Image', 'upload', 'manual', 'Manual GeoTIFF', 'GeoTIFF'].includes(selectedRecord.satellite_mode) ? 'GeoTIFF Image' : 'GEE Auto'}</span>
                <span className="badge badge-neutral">{new Date(selectedRecord.timestamp).toLocaleString()}</span>
              </div>
              <h2 style={{ fontSize: '20px', fontWeight: 800, color: 'var(--forest-primary)' }}>
                {selectedRecord.district} ({selectedRecord.season} {selectedRecord.year})
              </h2>
            </div>

            {/* Yield Output Banner */}
            <div style={{ background: 'var(--emerald-bg)', border: '1px solid var(--emerald-border)', borderRadius: '8px', padding: '16px', marginBottom: '18px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div>
                <div style={{ fontSize: '11px', color: 'var(--emerald-dark)', fontWeight: 600 }}>Predicted Rice Yield (WBTL-ConvLSTM)</div>
                <div className="font-mono" style={{ fontSize: '28px', fontWeight: 800, color: 'var(--forest-primary)', marginTop: '2px' }}>
                  {selectedRecord.predicted_yield.toLocaleString()} <span style={{ fontSize: '14px', fontWeight: 500, color: 'var(--text-muted)' }}>kg/ha</span>
                </div>
              </div>
              {selectedRecord.estimated_production && (
                <div style={{ textAlign: 'right' }}>
                  <div style={{ fontSize: '11px', color: 'var(--emerald-dark)' }}>Total Estimated Production</div>
                  <div className="font-mono" style={{ fontSize: '18px', fontWeight: 800, color: 'var(--emerald-dark)', marginTop: '2px' }}>
                    {selectedRecord.estimated_production} MT
                  </div>
                </div>
              )}
            </div>

            {/* Current Inputs Snapshot */}
            <div style={{ marginBottom: '18px' }}>
              <h4 style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '8px' }}>
                Historical Input Snapshot
              </h4>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(140px, 1fr))', gap: '8px', fontSize: '11px', background: '#f8fafc', padding: '12px', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
                <div>Fertilizer: <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.fertilizer_usage_kg_ha || selectedRecord.raw_inputs?.fertilizer || '—'} kg/ha</strong></div>
                <div>Soil pH: <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.soil_ph || '—'}</strong></div>
                <div>Soil Moisture: <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.soil_moisture_percent || selectedRecord.raw_inputs?.soil_moisture || '—'}%</strong></div>
                <div>Nitrogen (N): <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.n_kg_ha || selectedRecord.raw_inputs?.nitrogen || '—'} kg/ha</strong></div>
                <div>Phosphorus (P): <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.p_kg_ha || selectedRecord.raw_inputs?.phosphorus || '—'} kg/ha</strong></div>
                <div>Potassium (K): <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.k_kg_ha || selectedRecord.raw_inputs?.potassium || '—'} kg/ha</strong></div>
                <div>Pesticide: <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.pesticide_kg_ha || selectedRecord.raw_inputs?.pesticide || '—'} kg/ha</strong></div>
                <div>Peak EVI: <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.evi_max || selectedRecord.raw_inputs?.evi || '—'}</strong></div>
                <div>NDVI: <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.ndvi_max || selectedRecord.raw_inputs?.ndvi || '—'}</strong></div>
                <div>Rainfall: <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.rainfall_mm || selectedRecord.raw_inputs?.rainfall || '—'} mm</strong></div>
                <div>Air Temp: <strong style={{ color: 'var(--forest-primary)' }}>{selectedRecord.raw_inputs?.temperature_c || selectedRecord.raw_inputs?.temperature || '—'} °C</strong></div>
              </div>
            </div>

            {/* Prediction Drivers Snapshot */}
            {selectedRecord.shap_values && (
              <div style={{ marginBottom: '18px' }}>
                <h4 style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '8px' }}>
                  Prediction Drivers Snapshot (AT TIME OF PREDICTION)
                </h4>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                  {(selectedRecord.shap_values.prediction_drivers || selectedRecord.shap_values.feature_contributions || []).map((item, idx) => {
                    const sVal = item.shap_value || 0;
                    const isPos = sVal >= 0;
                    return (
                      <div key={idx} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '12px', padding: '8px 12px', borderRadius: '6px', background: '#f8fafc', border: '1px solid var(--border-subtle)' }}>
                        <div>
                          <strong style={{ color: 'var(--forest-primary)' }}>{item.label || item.feature}</strong>
                          {item.actual_value && (
                            <span style={{ fontSize: '10px', color: 'var(--text-muted)', marginLeft: '8px' }}>
                              (Input: {item.actual_value})
                            </span>
                          )}
                        </div>
                        <strong className="font-mono" style={{ color: isPos ? 'var(--emerald-dark)' : 'var(--rose-dark)' }}>
                          {isPos ? `+${sVal.toFixed(2)}` : sVal.toFixed(2)} kg/ha
                        </strong>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Agronomic Recommendations Snapshot */}
            {selectedRecord.agronomic_recommendations && selectedRecord.agronomic_recommendations.length > 0 && (
              <div>
                <h4 style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '8px' }}>
                  Agronomic Action Plan Snapshot ({selectedRecord.agronomic_recommendations.length} Rules Triggered)
                </h4>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  {selectedRecord.agronomic_recommendations.map((rec, idx) => {
                    const isRecurring = rec.recurrence_status === 'Recurring Issue';
                    const isNew = rec.recurrence_status === 'Newly Detected Issue';
                    return (
                      <div key={idx} style={{ background: '#f8fafc', border: '1px solid var(--border-subtle)', borderRadius: '6px', padding: '10px 12px', display: 'flex', flexDirection: 'column', gap: '4px', fontSize: '12px' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '6px', flexWrap: 'wrap' }}>
                          <span style={{ fontWeight: 700, color: 'var(--forest-primary)' }}>{rec.title}</span>
                          <span className={`badge ${isRecurring ? 'badge-amber' : (isNew ? 'badge-cyan' : 'badge-neutral')}`} style={{ fontSize: '9px' }}>
                            {isRecurring ? '🔄 Recurring' : (isNew ? '✨ Newly Detected' : 'ℹ Snapshot')}
                          </span>
                        </div>
                        {rec.trigger_reason && (
                          <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontStyle: 'italic' }}>
                            ⓘ Triggered by: {rec.trigger_reason}
                          </div>
                        )}
                        {rec.history_details && (
                          <div style={{ fontSize: '10px', color: isRecurring ? 'var(--amber-dark)' : 'var(--text-muted)' }}>
                            📅 {rec.history_details}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
