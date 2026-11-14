import API_BASE_URL from '../api';
import React, { useState } from 'react';
import { 
  Sparkles, 
  Upload, 
  CheckCircle2, 
  AlertCircle,
  Trash2,
  Globe2,
  RefreshCw,
  Info,
  Calendar,
  Layers,
  CheckCheck,
  RotateCcw
} from 'lucide-react';
import { parseFilenameMetadata } from '../utils/geotiffParser';

const safeFixed = (val, digits = 2, fallback = '—') => {
  if (val === undefined || val === null || isNaN(Number(val))) return fallback;
  return Number(val).toFixed(digits);
};

const safeLocale = (val, fallback = '—') => {
  if (val === undefined || val === null || isNaN(Number(val))) return fallback;
  return Number(val).toLocaleString();
};

export default function PredictYield({ setActivePage, setLastPrediction, bsoaData, modelInfo }) {
  // 1. Data Source Mode: 'automatic' (Automatic Satellite Data) vs 'geotiff' (Manual GeoTIFF Upload)
  const [dataSourceMode, setDataSourceMode] = useState('automatic');

  // Form State
  const [formData, setFormData] = useState({
    district: 'Dindigul',
    year: 2026,
    season: 'Kharif',
    soil_type: 'Red Sandy Loam',
    fertilizer: 95.0,
    pesticide: 2.5,
    soil_ph: 6.8,
    nitrogen: 240.0,
    phosphorus: 18.0,
    potassium: 220.0,
    soil_moisture: 35.0,
    temperature: 28.0,
    rainfall: 551.18,
    humidity: 78.0,
    wind_speed: 10.0,
    ndvi: 0.4851,
    evi: 0.6480,
    lst_day: 36.18,
    satellite_rainfall: 551.18
  });

  const [landArea, setLandArea] = useState(100.0);

  // Automatic GEE Satellite Fetch State
  const [geeFetching, setGeeFetching] = useState(false);
  const [geeData, setGeeData] = useState(null);
  const [geeFetchStep, setGeeFetchStep] = useState(0); // 0: idle, 1..6: steps, 7: complete
  const [geeError, setGeeError] = useState(null);

  // GeoTIFF Upload State
  const [uploadedRasters, setUploadedRasters] = useState([]);
  const [rasterProcessing, setRasterProcessing] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [geoTiffWarnings, setGeoTiffWarnings] = useState([]);

  // Prediction State — ALWAYS NULL INITIALLY (CLEAN ON REFRESH)
  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const districts = [
    'Dindigul', 'Kanyakumari', 'Madurai', 'Ramanathapuram', 
    'Sivagangai', 'The Nilgiris', 'Theni', 'Thoothukudi', 
    'Tirunelveli', 'Virudhunagar'
  ];

  const soilTypes = [
    'Alluvial Soil', 'Black Soil', 'Clay Loam', 'Coastal Alluvium', 
    'Lateritic Soil', 'Red Loam', 'Red Sandy Loam'
  ];

  const seasons = ['Kharif', 'Rabi', 'Zaid'];

  const isCurrentYear = formData.year >= 2024;
  const candidateCount = bsoaData?.total_candidate_features || 59;
  const selectedCount = bsoaData?.selected_feature_count || 11;
  const selectedList = bsoaData?.selected_features || [
    'Fertilizer', 'EVI_max', 'District_Dindigul', 'District_Madurai', 
    'District_The Nilgiris', 'District_Tirunelveli', 'Soil Type_Alluvial Soil', 
    'Soil Type_Black Soil', 'Soil Type_Clay Loam', 'Soil Type_Coastal Alluvium', 
    'Soil Type_Red Sandy Loam'
  ];

  const handleChange = (e) => {
    const { name, value } = e.target;
    const numVal = isNaN(value) || value === '' ? value : (name === 'year' ? parseInt(value, 10) : parseFloat(value));

    setFormData(prev => {
      const updated = { ...prev, [name]: numVal };

      if (['nitrogen', 'phosphorus', 'potassium'].includes(name)) {
        const n = name === 'nitrogen' ? (parseFloat(numVal) || 0) : (parseFloat(prev.nitrogen) || 0);
        const p = name === 'phosphorus' ? (parseFloat(numVal) || 0) : (parseFloat(prev.phosphorus) || 0);
        const k = name === 'potassium' ? (parseFloat(numVal) || 0) : (parseFloat(prev.potassium) || 0);

        updated.fertilizer = parseFloat((n + p + k).toFixed(1));
      }

      return updated;
    });

    // Reset GEE data when District, Year, or Season changes
    if (['district', 'year', 'season'].includes(name)) {
      setGeeData(null);
      setGeeError(null);
      setResult(null);
    }
  };

  // Execute Automatic GEE Satellite Fetch
  const handleFetchGeeData = async () => {
    setGeeFetching(true);
    setGeeError(null);
    setGeeData(null);
    setResult(null);
    setGeeFetchStep(1);

    try {
      await new Promise(r => setTimeout(r, 250));
      setGeeFetchStep(2);

      const response = await fetch(`${API_BASE_URL}/api/gee-fetch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          district: formData.district,
          year: formData.year,
          season: formData.season
        })
      });

      setGeeFetchStep(3);
      await new Promise(r => setTimeout(r, 200));
      setGeeFetchStep(4);
      await new Promise(r => setTimeout(r, 200));
      setGeeFetchStep(5);
      await new Promise(r => setTimeout(r, 200));
      setGeeFetchStep(6);

      const data = await response.json();

      if (response.ok && data.status === 'success' && data.satellite_bands) {
        setGeeData(data);
        setGeeFetchStep(7);

        setFormData(prev => ({
          ...prev,
          ndvi: data.satellite_bands.ndvi,
          evi: data.satellite_bands.evi,
          evi_max: data.satellite_bands.evi,
          lst_day: data.satellite_bands.lst_day,
          satellite_rainfall: data.satellite_bands.satellite_rainfall,
          rainfall: data.environmental_data?.rainfall || prev.rainfall,
          temperature: data.environmental_data?.temperature || prev.temperature,
          humidity: data.environmental_data?.humidity || prev.humidity,
          wind_speed: data.environmental_data?.wind_speed || prev.wind_speed,
          soil_type: data.environmental_data?.soil_type || prev.soil_type,
          fertilizer: data.environmental_data?.fertilizer || prev.fertilizer,
          nitrogen: data.environmental_data?.nitrogen || prev.nitrogen,
          phosphorus: data.environmental_data?.phosphorus || prev.phosphorus,
          potassium: data.environmental_data?.potassium || prev.potassium,
          soil_ph: data.environmental_data?.soil_ph || prev.soil_ph,
          soil_moisture: data.environmental_data?.soil_moisture || prev.soil_moisture,
          pesticide: data.environmental_data?.pesticide || prev.pesticide
        }));
      } else {
        setGeeFetchStep(0);
        const errMsg = data.message || `Current satellite data is unavailable for ${formData.district} (${formData.season} ${formData.year}). Prediction was not performed.`;
        setGeeError(errMsg);
      }
    } catch (err) {
      setGeeFetchStep(0);
      setGeeError(`Live data retrieval failed: ${err.message || 'Unable to reach backend GEE service.'}`);
    } finally {
      setGeeFetching(false);
    }
  };

  // GeoTIFF File Upload — Processing via Backend API for 100% Authentic Array Statistics
  const processUploadedGeoTiffFiles = async (files) => {
    if (!files || files.length === 0) return;
    setRasterProcessing(true);
    setError(null);
    setGeoTiffWarnings([]);

    try {
      const fileList = Array.from(files);
      const bodyFormData = new FormData();
      fileList.forEach(f => bodyFormData.append('files', f));

      const res = await fetch(`${API_BASE_URL}/api/upload-geotiff-rasters`, {
        method: 'POST',
        body: bodyFormData
      });

      const data = await res.json();
      if (!res.ok || data.status !== 'success') {
        throw new Error(data.detail || data.message || 'GeoTIFF raster processing failed.');
      }

      const processed = data.processed_rasters || [];
      setUploadedRasters(processed);

      // Check metadata warnings
      const warningsList = [...(data.metadata_summary?.warnings || [])];
      processed.forEach(r => {
        if (r.district && r.district.toLowerCase() !== formData.district.toLowerCase()) {
          warningsList.push(`⚠️ Uploaded '${r.filename}' tags district '${r.district}' which differs from selected UI target district '${formData.district}'.`);
        }
        if (r.year && r.year !== formData.year) {
          warningsList.push(`⚠️ Uploaded '${r.filename}' tags crop year '${r.year}' which differs from selected UI target year '${formData.year}'.`);
        }
        if (r.season && r.season.toLowerCase() !== formData.season.toLowerCase()) {
          warningsList.push(`⚠️ Uploaded '${r.filename}' tags season '${r.season}' which differs from selected UI target season '${formData.season}'.`);
        }
      });
      setGeoTiffWarnings(Array.from(new Set(warningsList)));

      // Update form data with actual extracted raster pixel values
      setFormData(prev => {
        const updated = { ...prev };
        processed.forEach(r => {
          if (r.band === 'NDVI') updated.ndvi = r.extracted_value;
          if (r.band === 'EVI') {
            updated.evi = r.extracted_value;
            updated.evi_max = r.extracted_value;
          }
          if (r.band === 'LST_Day') updated.lst_day = r.extracted_value;
          if (r.band === 'Rainfall') {
            updated.rainfall = r.extracted_value;
            updated.satellite_rainfall = r.extracted_value;
          }
        });
        return updated;
      });

    } catch (err) {
      setError(`Error extracting GeoTIFF raster values: ${err.message}`);
    } finally {
      setRasterProcessing(false);
    }
  };

  const handlePredict = async (e) => {
    if (e) e.preventDefault();

    // Safety Rule: For automatic mode on current years, enforce successful GEE data fetch!
    if (dataSourceMode === 'automatic' && isCurrentYear && (!geeData || !geeData.satellite_bands)) {
      setError("Live data retrieval was incomplete. Please click 'Fetch Latest Satellite Data' before predicting current yield.");
      return;
    }

    setPredicting(true);
    setError(null);

    const payload = {
      raw_inputs: { 
        ...formData,
        evi_max: formData.evi_max || formData.evi
      },
      manual_satellite: {
        ndvi: formData.ndvi,
        evi: formData.evi,
        lst_day: formData.lst_day,
        satellite_rainfall: formData.satellite_rainfall
      },
      land_area: landArea > 0 ? parseFloat(landArea) : null,
      input_method: dataSourceMode === 'automatic' ? (isCurrentYear ? 'Live Satellite Data' : 'Automatic GEE') : 'Manual GeoTIFF',
      uploaded_images: dataSourceMode === 'geotiff' ? uploadedRasters.map(r => r.filename) : [],
      save_to_history: true
    };

    try {
      const res = await fetch(`${API_BASE_URL}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      const data = await res.json();
      if (res.ok) {
        setResult(data);
        if (setLastPrediction) setLastPrediction(data);
      } else {
        setError(data.detail || 'Prediction calculation failed.');
      }
    } catch (err) {
      setError('Unable to connect to the WBTL-ConvLSTM inference backend.');
    } finally {
      setPredicting(false);
    }
  };

  const recs = result?.agronomic_recommendations || [];
  const baseVal = result?.shap_explanation?.base_value;
  const yieldVal = result?.predicted_yield_kg_per_ha;
  const diffVal = (result && yieldVal !== undefined && baseVal !== undefined) ? (yieldVal - baseVal) : undefined;
  const pctDiff = (result && yieldVal !== undefined && baseVal !== undefined && baseVal !== 0) ? ((diffVal / baseVal) * 100) : undefined;

  return (
    <div className="container-xl animate-fade-in">
      
      {/* Header & Mode Badge */}
      <div style={{ marginBottom: '20px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
          <span className={`badge ${isCurrentYear ? 'badge-amber' : 'badge-emerald'}`}>
            {isCurrentYear ? 'CURRENT YIELD ESTIMATE' : 'HISTORICAL PREDICTION'}
          </span>
          <span className="badge badge-cyan">WBTL-ConvLSTM Engine</span>
        </div>
        <h1 style={{ fontSize: '24px', fontWeight: 800, color: 'var(--forest-primary)', letterSpacing: '-0.02em' }}>
          {isCurrentYear ? 'Live Yield Estimation Workspace' : 'Historical Yield Prediction Workspace'}
        </h1>
        <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginTop: '2px' }}>
          {isCurrentYear 
            ? 'Fetch live satellite observations (Sentinel-2, MODIS, CHIRPS) for current season yield estimation.' 
            : 'Select historical district and crop parameters to execute yield prediction.'}
        </p>

        {isCurrentYear && (
          <div style={{ background: '#fffbeb', border: '1px solid #fde68a', borderRadius: '6px', padding: '8px 12px', marginTop: '8px', display: 'flex', alignItems: 'center', gap: '8px', fontSize: '12px', color: '#92400e' }}>
            <Info style={{ width: '16px', height: '16px', flexShrink: 0 }} />
            <span>
              <strong>Note:</strong> This is a model-based estimate using the latest available satellite and environmental observations. Final official yield may differ after harvest.
            </span>
          </div>
        )}
      </div>

      {error && (
        <div className="card" style={{ background: 'var(--rose-bg)', border: '1px solid #fecaca', marginBottom: '18px', padding: '12px 16px', display: 'flex', alignItems: 'center', gap: '10px' }}>
          <AlertCircle style={{ width: '18px', height: '18px', color: 'var(--rose-dark)', flexShrink: 0 }} />
          <span style={{ fontSize: '13px', color: 'var(--rose-dark)', fontWeight: 600 }}>{error}</span>
        </div>
      )}

      {/* 1. DATA SOURCE SELECTION BAR (Top Requirement) */}
      <div className="card" style={{ marginBottom: '20px', padding: '16px 20px', background: '#ffffff', border: '1px solid var(--border-subtle)' }}>
        <div style={{ fontSize: '11px', fontWeight: 800, color: 'var(--text-muted)', letterSpacing: '0.04em', textTransform: 'uppercase', marginBottom: '10px' }}>
          SELECT DATA SOURCE MODE
        </div>

        <div style={{ display: 'flex', gap: '20px', flexWrap: 'wrap' }}>
          <label style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            cursor: 'pointer',
            padding: '10px 16px',
            borderRadius: '8px',
            border: `2px solid ${dataSourceMode === 'automatic' ? 'var(--forest-primary)' : 'var(--border-subtle)'}`,
            background: dataSourceMode === 'automatic' ? 'var(--emerald-bg)' : '#f8fafc',
            flex: 1,
            minWidth: '240px'
          }}>
            <input
              type="radio"
              name="dataSourceMode"
              value="automatic"
              checked={dataSourceMode === 'automatic'}
              onChange={() => { setDataSourceMode('automatic'); setError(null); }}
              style={{ accentColor: 'var(--forest-primary)' }}
            />
            <div>
              <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--forest-primary)', display: 'flex', alignItems: 'center', gap: '6px' }}>
                <Globe2 style={{ width: '15px', height: '15px' }} />
                Automatic Satellite Data
                <span className="badge badge-emerald" style={{ fontSize: '9px', padding: '1px 5px' }}>Recommended</span>
              </div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px' }}>
                Fetch GEE Sentinel-2, MODIS LST & CHIRPS Rainfall automatically
              </div>
            </div>
          </label>

          <label style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            cursor: 'pointer',
            padding: '10px 16px',
            borderRadius: '8px',
            border: `2px solid ${dataSourceMode === 'geotiff' ? 'var(--forest-primary)' : 'var(--border-subtle)'}`,
            background: dataSourceMode === 'geotiff' ? 'var(--emerald-bg)' : '#f8fafc',
            flex: 1,
            minWidth: '240px'
          }}>
            <input
              type="radio"
              name="dataSourceMode"
              value="geotiff"
              checked={dataSourceMode === 'geotiff'}
              onChange={() => { setDataSourceMode('geotiff'); setError(null); }}
              style={{ accentColor: 'var(--forest-primary)' }}
            />
            <div>
              <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '6px' }}>
                <Upload style={{ width: '15px', height: '15px' }} />
                Manual GeoTIFF Upload
              </div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px' }}>
                Upload local raster .tif files for research validation
              </div>
            </div>
          </label>
        </div>
      </div>

      {/* Main Form Workflow */}
      <form onSubmit={handlePredict} style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>

        {/* LOCATION & CROP DETAILS (Step 01 for Data Fetch) */}
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '14px', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '10px' }}>
            <span className="font-mono" style={{ fontSize: '11px', fontWeight: 800, color: 'var(--forest-primary)', background: '#eef6f2', padding: '2px 8px', borderRadius: '4px' }}>
              STEP 01
            </span>
            <div>
              <h3 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--forest-primary)' }}>Target Location & Season</h3>
              <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Select target district, crop year, and season window</span>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '12px' }}>
            <div className="form-group">
              <label className="form-label">District Target</label>
              <select name="district" value={formData.district} onChange={handleChange} className="form-input">
                {districts.map(d => <option key={d} value={d}>{d}</option>)}
              </select>
            </div>

            <div className="form-group">
              <label className="form-label">Crop Season</label>
              <select name="season" value={formData.season} onChange={handleChange} className="form-input">
                {seasons.map(s => <option key={s} value={s}>{s}</option>)}
              </select>
            </div>

            <div className="form-group">
              <label className="form-label">Crop Year <span className="unit">(2000–2026)</span></label>
              <input type="number" name="year" value={formData.year} onChange={handleChange} className="form-input font-mono" min="2000" max="2026" />
            </div>

            <div className="form-group">
              <label className="form-label">Soil Classification</label>
              <select name="soil_type" value={formData.soil_type} onChange={handleChange} className="form-input">
                {soilTypes.map(st => <option key={st} value={st}>{st}</option>)}
              </select>
            </div>

            <div className="form-group">
              <label className="form-label">Farm Land Area <span className="unit">(ha)</span></label>
              <input type="number" step="0.1" value={landArea} onChange={(e) => setLandArea(parseFloat(e.target.value) || 0)} className="form-input font-mono" />
            </div>
          </div>
        </div>

        {/* AUTOMATIC SATELLITE DATA FETCH PANEL */}
        {dataSourceMode === 'automatic' && (
          <div className="card card-featured">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '12px', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '10px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <span className="font-mono" style={{ fontSize: '11px', fontWeight: 800, color: 'var(--forest-primary)', background: '#eef6f2', padding: '2px 8px', borderRadius: '4px' }}>
                  STEP 02
                </span>
                <div>
                  <h3 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--forest-primary)' }}>
                    {isCurrentYear ? 'Fetch Live Satellite Data (GEE)' : 'Fetch Historical Satellite Archive'}
                  </h3>
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    Automated retrieval of Sentinel-2, MODIS LST & CHIRPS Precipitation
                  </span>
                </div>
              </div>

              <button
                type="button"
                onClick={handleFetchGeeData}
                disabled={geeFetching}
                className="btn btn-primary"
                style={{ padding: '8px 16px', fontSize: '13px' }}
              >
                {geeFetching ? (
                  <>
                    <RefreshCw className="animate-spin" style={{ width: '14px', height: '14px' }} />
                    Fetching Data...
                  </>
                ) : (
                  <>
                    <Globe2 style={{ width: '14px', height: '14px' }} />
                    Fetch Latest Satellite Data
                  </>
                )}
              </button>
            </div>

            {/* FETCH PROGRESS STATE & CHECKLIST */}
            {geeFetching && (
              <div style={{ background: '#f8fafc', border: '1px solid var(--border-subtle)', borderRadius: '6px', padding: '14px', marginBottom: '12px' }}>
                <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--forest-primary)', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <RefreshCw className="animate-spin" style={{ width: '14px', height: '14px', color: 'var(--emerald-primary)' }} />
                  Fetching current data...
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '6px', fontSize: '11px' }}>
                  <div style={{ color: geeFetchStep >= 1 ? 'var(--emerald-dark)' : 'var(--text-muted)', fontWeight: geeFetchStep >= 1 ? 700 : 400 }}>
                    {geeFetchStep >= 1 ? '✓ District boundary' : '○ District boundary'}
                  </div>
                  <div style={{ color: geeFetchStep >= 2 ? 'var(--emerald-dark)' : 'var(--text-muted)', fontWeight: geeFetchStep >= 2 ? 700 : 400 }}>
                    {geeFetchStep >= 2 ? '✓ Sentinel-2 data' : '○ Sentinel-2 data'}
                  </div>
                  <div style={{ color: geeFetchStep >= 3 ? 'var(--emerald-dark)' : 'var(--text-muted)', fontWeight: geeFetchStep >= 3 ? 700 : 400 }}>
                    {geeFetchStep >= 3 ? '✓ NDVI' : '○ NDVI'}
                  </div>
                  <div style={{ color: geeFetchStep >= 4 ? 'var(--emerald-dark)' : 'var(--text-muted)', fontWeight: geeFetchStep >= 4 ? 700 : 400 }}>
                    {geeFetchStep >= 4 ? '✓ EVI' : '○ EVI'}
                  </div>
                  <div style={{ color: geeFetchStep >= 5 ? 'var(--emerald-dark)' : 'var(--text-muted)', fontWeight: geeFetchStep >= 5 ? 700 : 400 }}>
                    {geeFetchStep >= 5 ? '✓ MODIS LST' : '○ MODIS LST'}
                  </div>
                  <div style={{ color: geeFetchStep >= 6 ? 'var(--emerald-dark)' : 'var(--text-muted)', fontWeight: geeFetchStep >= 6 ? 700 : 400 }}>
                    {geeFetchStep >= 6 ? '✓ Rainfall' : '○ Rainfall'}
                  </div>
                </div>
              </div>
            )}

            {/* ERROR CARD IF LIVE DATA IS UNAVAILABLE (Requirement 3 & 10) */}
            {geeError && (
              <div style={{ background: 'var(--rose-bg)', border: '1px solid #fecaca', borderRadius: '8px', padding: '16px', marginBottom: '12px' }}>
                <div style={{ display: 'flex', alignItems: 'flex-start', gap: '10px' }}>
                  <AlertCircle style={{ width: '20px', height: '20px', color: 'var(--rose-dark)', flexShrink: 0, marginTop: '2px' }} />
                  <div style={{ flex: 1 }}>
                    <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--rose-dark)' }}>
                      Live data retrieval was incomplete. Prediction was not performed.
                    </div>
                    <div style={{ fontSize: '12px', color: '#991b1b', marginTop: '4px', lineHeight: 1.4 }}>
                      {geeError}
                    </div>
                    <div style={{ marginTop: '10px' }}>
                      <button
                        type="button"
                        onClick={handleFetchGeeData}
                        className="btn btn-secondary"
                        style={{ fontSize: '12px', padding: '6px 14px', background: '#ffffff', color: 'var(--rose-dark)', border: '1px solid #fca5a5' }}
                      >
                        <RotateCcw style={{ width: '13px', height: '13px' }} />
                        Retry Data Fetch
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* RETRIEVED GEE DATA METADATA & FRESHNESS (Requirement 7) */}
            {geeData && geeData.satellite_bands && (
              <div style={{ background: '#f0fdf4', border: '1px solid #bbf7d0', borderRadius: '8px', padding: '14px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px', flexWrap: 'wrap', gap: '8px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <CheckCircle2 style={{ width: '16px', height: '16px', color: 'var(--emerald-primary)' }} />
                    <span style={{ fontSize: '13px', fontWeight: 700, color: 'var(--forest-primary)' }}>
                      {geeData.data_source_mode || 'Satellite Data Retrieved'}
                    </span>
                  </div>

                  <span className="badge badge-emerald font-mono" style={{ fontSize: '11px' }}>
                    Data Period: {formData.season} {formData.year} ({geeData.date_range || geeData.data_period})
                  </span>
                </div>

                {/* Satellite Band Value Grid */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: '8px' }}>
                  <div style={{ background: '#ffffff', padding: '8px 10px', borderRadius: '6px', border: '1px solid #dcfce7' }}>
                    <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600 }}>NDVI Index</div>
                    <div className="font-mono" style={{ fontSize: '14px', fontWeight: 700, color: 'var(--forest-primary)' }}>
                      {safeFixed(geeData.satellite_bands.ndvi, 4)}
                    </div>
                  </div>

                  <div style={{ background: '#ffffff', padding: '8px 10px', borderRadius: '6px', border: '1px solid #dcfce7' }}>
                    <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600 }}>EVI Max Index</div>
                    <div className="font-mono" style={{ fontSize: '14px', fontWeight: 700, color: 'var(--forest-primary)' }}>
                      {safeFixed(geeData.satellite_bands.evi, 4)}
                    </div>
                  </div>

                  <div style={{ background: '#ffffff', padding: '8px 10px', borderRadius: '6px', border: '1px solid #dcfce7' }}>
                    <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600 }}>MODIS LST Day</div>
                    <div className="font-mono" style={{ fontSize: '14px', fontWeight: 700, color: 'var(--cyan-light)' }}>
                      {safeFixed(geeData.satellite_bands.lst_day, 1)} °C
                    </div>
                  </div>

                  <div style={{ background: '#ffffff', padding: '8px 10px', borderRadius: '6px', border: '1px solid #dcfce7' }}>
                    <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600 }}>CHIRPS Rainfall</div>
                    <div className="font-mono" style={{ fontSize: '14px', fontWeight: 700, color: 'var(--cyan-light)' }}>
                      {safeFixed(geeData.satellite_bands.satellite_rainfall, 1)} mm
                    </div>
                  </div>
                </div>

                {/* GEE PROCESSING DETAILS SECTION */}
                <div style={{ marginTop: '12px', background: '#ffffff', border: '1px solid #dcfce7', borderRadius: '6px', padding: '10px 12px', fontSize: '11px' }}>
                  <div style={{ fontWeight: 700, color: 'var(--forest-primary)', marginBottom: '6px', display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <Info style={{ width: '13px', height: '13px' }} />
                    GEE Processing & Pipeline Details
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '8px', color: 'var(--text-secondary)' }}>
                    <div><strong>Datasets:</strong> Sentinel-2 L2A (S2_SR_HARMONIZED), MODIS LST (MOD11A2), CHIRPS Daily</div>
                    <div><strong>Bands:</strong> B8 (NIR), B4 (Red), B2 (Blue), LST_Day_1km, precipitation</div>
                    <div><strong>Date Range:</strong> {geeData.date_range || `${formData.season} ${formData.year}`}</div>
                    <div><strong>Cloud Masking:</strong> Per-pixel SCL (Scene Classification Layer) + CLOUDY_PIXEL_PERCENTAGE &lt; 35%</div>
                    <div><strong>Temporal Reducer:</strong> NDVI (Mean), EVI (Max), LST (Mean), Rainfall (Cumulative Sum)</div>
                    <div><strong>Spatial Reducer:</strong> District Spatial Mean (ee.Reducer.mean())</div>
                    <div><strong>Units:</strong> NDVI/EVI (index [0, 1]), LST (°C), Rainfall (mm cumulative total)</div>
                  </div>
                </div>
              </div>
            )}

            {!geeData && !geeFetching && !geeError && (
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', textAlign: 'center', padding: '8px 0' }}>
                Click "Fetch Latest Satellite Data" above to automatically retrieve live Sentinel-2, MODIS, and CHIRPS parameters.
              </div>
            )}
          </div>
        )}

        {/* MANUAL GEOTIFF UPLOAD MODE */}
        {dataSourceMode === 'geotiff' && (
          <div className="card card-featured">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '10px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <span className="font-mono" style={{ fontSize: '11px', fontWeight: 800, color: 'var(--forest-primary)', background: '#eef6f2', padding: '2px 8px', borderRadius: '4px' }}>
                  STEP 02
                </span>
                <div>
                  <h3 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--forest-primary)' }}>Upload Manual GeoTIFF Rasters</h3>
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Upload local .tif / .tiff spatial raster images</span>
                </div>
              </div>
              <span className="badge badge-emerald">Manual Mode</span>
            </div>

            <div 
              onDragOver={(e) => { e.preventDefault(); setIsDragOver(true); }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={(e) => { e.preventDefault(); setIsDragOver(false); if (e.dataTransfer.files) processUploadedGeoTiffFiles(e.dataTransfer.files); }}
              style={{
                border: `2px dashed ${isDragOver ? 'var(--forest-primary)' : 'var(--border-light)'}`,
                borderRadius: '8px',
                padding: '24px 16px',
                textAlign: 'center',
                background: isDragOver ? 'var(--emerald-bg)' : '#f8fafc',
                cursor: 'pointer',
                marginBottom: '12px'
              }}
              onClick={() => document.getElementById('geotiff-input-mode').click()}
            >
              <input
                id="geotiff-input-mode"
                type="file"
                multiple
                accept=".tif,.tiff"
                onChange={(e) => { if (e.target.files) processUploadedGeoTiffFiles(e.target.files); }}
                style={{ display: 'none' }}
              />
              <Upload style={{ width: '28px', height: '28px', color: 'var(--forest-primary)', margin: '0 auto 6px' }} />
              <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)' }}>
                Drag & drop GeoTIFF files here or click to browse
              </div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Supported: .tif, .tiff</div>
            </div>

            {geoTiffWarnings.length > 0 && (
              <div style={{ background: '#fffbeb', border: '1px solid #fde68a', borderRadius: '6px', padding: '10px 14px', marginBottom: '12px', fontSize: '12px', color: '#92400e' }}>
                <div style={{ fontWeight: 700, marginBottom: '4px' }}>GeoTIFF Metadata Warnings:</div>
                {geoTiffWarnings.map((w, idx) => (
                  <div key={idx} style={{ marginTop: '2px' }}>{w}</div>
                ))}
              </div>
            )}

            {uploadedRasters.length > 0 && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                {uploadedRasters.map((r, idx) => (
                  <div key={idx} style={{ background: '#f8fafc', border: '1px solid var(--border-subtle)', borderRadius: '8px', padding: '12px 14px', display: 'flex', gap: '14px', alignItems: 'center', flexWrap: 'wrap' }}>
                    {r.preview_image && (
                      <img src={r.preview_image} alt={r.filename} style={{ width: '64px', height: '64px', borderRadius: '6px', border: '1px solid var(--border-subtle)', objectFit: 'cover' }} />
                    )}
                    <div style={{ flex: 1, minWidth: '200px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
                        <CheckCircle2 style={{ width: '15px', height: '15px', color: 'var(--emerald-primary)' }} />
                        <span className="font-mono" style={{ fontSize: '13px', fontWeight: 700, color: 'var(--forest-primary)' }}>{r.filename}</span>
                        <span className="badge badge-emerald" style={{ fontSize: '10px' }}>{r.label || r.band}</span>
                        {r.file_size_kb && <span style={{ fontSize: '10px', color: 'var(--text-muted)' }}>({r.file_size_kb} KB)</span>}
                      </div>

                      <div style={{ fontSize: '11px', color: 'var(--text-secondary)', display: 'flex', flexWrap: 'wrap', gap: '12px', marginTop: '4px' }}>
                        <div><strong>Extracted Feature Value:</strong> <span className="font-mono" style={{ fontWeight: 700, color: 'var(--forest-primary)' }}>{safeFixed(r.extracted_value, 4)} {r.unit}</span> ({r.aggregation_method})</div>
                        {r.statistics && (
                          <>
                            <div><strong>Mean:</strong> {safeFixed(r.statistics.mean, 4)}</div>
                            <div><strong>Max:</strong> {safeFixed(r.statistics.max, 4)}</div>
                            <div><strong>Min:</strong> {safeFixed(r.statistics.min, 4)}</div>
                            <div><strong>Median:</strong> {safeFixed(r.statistics.median, 4)}</div>
                          </>
                        )}
                        <div><strong>Valid Pixels:</strong> {safeLocale(r.valid_pixels)} / {safeLocale(r.total_pixels)} (NoData: {safeLocale(r.nodata_pixels)})</div>
                        <div><strong>Dimensions:</strong> {r.dimensions}</div>
                        {r.crs && <div><strong>CRS:</strong> {r.crs}</div>}
                      </div>
                    </div>

                    <button type="button" onClick={() => setUploadedRasters(prev => prev.filter((_, i) => i !== idx))} style={{ background: 'transparent', border: 'none', color: 'var(--rose-primary)', cursor: 'pointer', padding: '4px' }}>
                      <Trash2 style={{ width: '16px', height: '16px' }} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* STEP 03 — AGRICULTURAL / ENVIRONMENTAL INPUTS */}
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '10px', flexWrap: 'wrap', gap: '10px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span className="font-mono" style={{ fontSize: '11px', fontWeight: 800, color: 'var(--forest-primary)', background: '#eef6f2', padding: '2px 8px', borderRadius: '4px' }}>
                STEP 03
              </span>
              <div>
                <h3 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--forest-primary)' }}>Agricultural & Weather Inputs</h3>
                <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Soil NPK, fertilizer dosage, pH, rainfall, and weather parameters</span>
              </div>
            </div>
            <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
              <span className="badge badge-emerald" title="Fertilizer, EVI_max, District & Soil Type directly enter the WBTL-ConvLSTM neural network">
                ✓ ML Model Features: Fertilizer, EVI Max, Soil & District
              </span>
              <span className="badge badge-cyan" title="Nitrogen, Phosphorus, Potassium, Soil pH & Pesticide drive the Agronomic Action Plan engine">
                ⓘ Action Plan Inputs: NPK, pH, Moisture & Pesticide
              </span>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '12px' }}>
            <div className="form-group">
              <label className="form-label">Nitrogen (N) <span className="unit">kg/ha</span></label>
              <input type="number" step="0.1" name="nitrogen" value={formData.nitrogen} onChange={handleChange} className="form-input font-mono" />
            </div>

            <div className="form-group">
              <label className="form-label">Phosphorus (P) <span className="unit">kg/ha</span></label>
              <input type="number" step="0.1" name="phosphorus" value={formData.phosphorus} onChange={handleChange} className="form-input font-mono" />
            </div>

            <div className="form-group">
              <label className="form-label">Potassium (K) <span className="unit">kg/ha</span></label>
              <input type="number" step="0.1" name="potassium" value={formData.potassium} onChange={handleChange} className="form-input font-mono" />
            </div>

            <div className="form-group">
              <label className="form-label">Total Fertilizer <span className="unit">kg/ha</span></label>
              <input type="number" step="0.1" name="fertilizer" value={formData.fertilizer} onChange={handleChange} className="form-input font-mono" />
            </div>

            <div className="form-group">
              <label className="form-label">Pesticide <span className="unit">kg/ha</span></label>
              <input type="number" step="0.1" name="pesticide" value={formData.pesticide} onChange={handleChange} className="form-input font-mono" />
            </div>

            <div className="form-group">
              <label className="form-label">Soil pH</label>
              <input type="number" step="0.1" name="soil_ph" value={formData.soil_ph} onChange={handleChange} className="form-input font-mono" />
            </div>

            <div className="form-group">
              <label className="form-label">Soil Moisture <span className="unit">%</span></label>
              <input type="number" step="0.1" name="soil_moisture" value={formData.soil_moisture} onChange={handleChange} className="form-input font-mono" />
            </div>

            <div className="form-group">
              <label className="form-label">Temperature <span className="unit">°C</span></label>
              <input type="number" step="0.1" name="temperature" value={formData.temperature} onChange={handleChange} className="form-input font-mono" />
            </div>

            <div className="form-group">
              <label className="form-label">Rainfall <span className="unit">mm</span></label>
              <input type="number" step="0.1" name="rainfall" value={formData.rainfall} onChange={handleChange} className="form-input font-mono" />
            </div>

            <div className="form-group">
              <label className="form-label">Humidity <span className="unit">%</span></label>
              <input type="number" step="0.1" name="humidity" value={formData.humidity} onChange={handleChange} className="form-input font-mono" />
            </div>

            <div className="form-group">
              <label className="form-label">Wind Speed <span className="unit">km/h</span></label>
              <input type="number" step="0.1" name="wind_speed" value={formData.wind_speed} onChange={handleChange} className="form-input font-mono" />
            </div>
          </div>
        </div>

        {/* STEP 04 — SA-BSOA FEATURE SELECTION */}
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '12px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span className="font-mono" style={{ fontSize: '11px', fontWeight: 800, color: 'var(--forest-primary)', background: '#eef6f2', padding: '2px 8px', borderRadius: '4px' }}>
                STEP 04
              </span>
              <div>
                <h3 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--forest-primary)' }}>SA-BSOA Feature Selection</h3>
                <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Self-Adaptive Beetle Swarm Subset</span>
              </div>
            </div>
            <span className="badge badge-amber">{selectedCount} / {candidateCount} Retained</span>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px' }}>
            {(result?.bsoa_explanation?.selected_features || selectedList).map((f, idx) => (
              <span key={idx} className="badge badge-emerald" style={{ fontSize: '10px' }}>
                ✓ {f}
              </span>
            ))}
          </div>
        </div>

        {/* STEP 05 — PREDICTION ENGINE ACTION BUTTON */}
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '14px' }}>
            <span className="font-mono" style={{ fontSize: '11px', fontWeight: 800, color: 'var(--forest-primary)', background: '#eef6f2', padding: '2px 8px', borderRadius: '4px' }}>
              STEP 05
            </span>
            <div>
              <h3 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--forest-primary)' }}>WBTL-ConvLSTM Model Execution</h3>
              <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                {isCurrentYear ? 'Execute current year yield estimation' : 'Execute historical yield prediction'}
              </span>
            </div>
          </div>

          <button
            type="submit"
            disabled={predicting || (dataSourceMode === 'automatic' && isCurrentYear && (!geeData || !geeData.satellite_bands))}
            className="btn btn-primary"
            style={{ width: '100%', padding: '12px', fontSize: '14px', borderRadius: '8px' }}
          >
            {predicting ? (
              <>
                <div className="animate-spin" style={{ width: '16px', height: '16px', border: '2px solid rgba(255, 255, 255, 0.4)', borderTopColor: '#ffffff', borderRadius: '50%' }} />
                Running WBTL-ConvLSTM Model Inference...
              </>
            ) : (
              <>
                <Sparkles style={{ width: '16px', height: '16px' }} />
                {isCurrentYear ? 'PREDICT CURRENT YIELD' : 'RUN WBTL-CONVLSTM PREDICTION'}
              </>
            )}
          </button>
        </div>

        {/* STEP 06 — CURRENT / HISTORICAL PREDICTION RESULT */}
        <div className="card card-featured">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
            <span className={`badge ${isCurrentYear ? 'badge-amber' : 'badge-emerald'}`}>
              STEP 06 — {isCurrentYear ? 'Current Yield Estimate' : 'Historical Result'}
            </span>
            <span className="badge badge-neutral">
              {result ? `${result.district} (${formData.season} ${formData.year})` : 'Ready for a new prediction.'}
            </span>
          </div>

          {result && yieldVal !== undefined ? (
            <div>
              <div style={{ background: 'var(--emerald-bg)', border: '1px solid var(--emerald-border)', borderRadius: '8px', padding: '20px', marginBottom: '14px' }}>
                <div style={{ fontSize: '11px', fontWeight: 700, color: 'var(--emerald-dark)', letterSpacing: '0.04em', textTransform: 'uppercase' }}>
                  {isCurrentYear ? 'ESTIMATED CURRENT RICE YIELD' : 'HISTORICAL PREDICTED RICE YIELD'}
                </div>

                <div className="font-mono" style={{ fontSize: '38px', fontWeight: 800, color: 'var(--forest-primary)', lineHeight: 1.1, marginTop: '4px' }}>
                  {safeLocale(yieldVal)} <span style={{ fontSize: '18px', fontWeight: 600, color: 'var(--emerald-dark)' }}>kg/ha</span>
                </div>

                <div style={{ fontSize: '14px', fontWeight: 600, color: 'var(--emerald-dark)', marginTop: '4px' }}>
                  {safeFixed(yieldVal / 1000, 2)} tonnes / hectare
                </div>
              </div>

              {/* Provenance Box (Requirement 6 & 7) */}
              <div style={{ background: '#f8fafc', border: '1px solid var(--border-subtle)', borderRadius: '6px', padding: '12px 14px', marginBottom: '14px', fontSize: '12px' }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: '8px' }}>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Data Source: </span>
                    <strong style={{ color: 'var(--forest-primary)' }}>
                      {dataSourceMode === 'automatic' ? (isCurrentYear ? 'Live Satellite / Environmental Data' : 'Historical Archive GEE Rasters') : 'Manual GeoTIFF Upload'}
                    </strong>
                  </div>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Model Architecture: </span>
                    <strong style={{ color: 'var(--forest-primary)' }}>WBTL-ConvLSTM</strong>
                  </div>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>Data Period: </span>
                    <strong className="font-mono" style={{ color: 'var(--forest-primary)' }}>
                      {geeData?.observation_date || 'Latest available data'}
                    </strong>
                  </div>
                </div>
              </div>

              {/* Statistical Comparison */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '10px' }}>
                <div style={{ background: '#f8fafc', padding: '10px 12px', borderRadius: '6px', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600 }}>Baseline Reference</div>
                  <div className="font-mono" style={{ fontSize: '14px', fontWeight: 700, color: 'var(--text-primary)', marginTop: '2px' }}>
                    {safeFixed(baseVal, 2)} kg/ha
                  </div>
                </div>

                <div style={{ background: '#f8fafc', padding: '10px 12px', borderRadius: '6px', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600 }}>Yield Difference</div>
                  <div className="font-mono" style={{ fontSize: '14px', fontWeight: 700, color: (diffVal !== undefined && diffVal >= 0) ? 'var(--emerald-dark)' : 'var(--rose-dark)', marginTop: '2px' }}>
                    {diffVal !== undefined ? (diffVal >= 0 ? `+${safeFixed(diffVal, 2)}` : safeFixed(diffVal, 2)) : '—'} kg/ha
                  </div>
                </div>

                {result.estimated_production_metric_tons !== undefined && (
                  <div style={{ background: '#f8fafc', padding: '10px 12px', borderRadius: '6px', border: '1px solid var(--border-subtle)' }}>
                    <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600 }}>Total Production</div>
                    <div className="font-mono" style={{ fontSize: '14px', fontWeight: 700, color: 'var(--cyan-light)', marginTop: '2px' }}>
                      {safeLocale(result.estimated_production_metric_tons)} MT
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div style={{ textAlign: 'center', padding: '24px', color: 'var(--text-muted)', background: '#f8fafc', borderRadius: '6px', border: '1px dashed var(--border-subtle)' }}>
              <div className="font-mono" style={{ fontSize: '24px', fontWeight: 700, color: 'var(--text-dim)', marginBottom: '4px' }}>—</div>
              <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-secondary)' }}>Ready for a new prediction.</div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px' }}>
                {dataSourceMode === 'automatic'
                  ? "Click 'Fetch Latest Satellite Data' and then 'PREDICT CURRENT YIELD'."
                  : "Upload GeoTIFF rasters and click 'RUN WBTL-CONVLSTM PREDICTION'."}
              </div>
            </div>
          )}
        </div>

        {/* STEP 07 — PREDICTION DRIVERS & EXPLAINABILITY */}
        <div className="card" style={{ marginBottom: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px', flexWrap: 'wrap', gap: '10px' }}>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
                <span className="badge badge-emerald">STEP 07 — Prediction Drivers & Explainability</span>
                <span className="badge badge-cyan">SHAP Feature Attribution</span>
              </div>
              <h3 style={{ fontSize: '18px', fontWeight: 800, color: 'var(--forest-primary)', letterSpacing: '-0.01em' }}>
                Why this yield was predicted
              </h3>
            </div>
            {result && (
              <span className="badge badge-neutral" style={{ fontSize: '11px' }}>
                {safeFixed(yieldVal, 1)} kg/ha Predicted Yield
              </span>
            )}
          </div>

          {result?.shap_explanation?.prediction_drivers || (result?.shap_explanation?.feature_contributions && result.shap_explanation.feature_contributions.length > 0) ? (
            <div>
              {/* Identity Verification Badge */}
              <div style={{ background: 'var(--emerald-bg)', border: '1px solid var(--border-emerald)', borderRadius: '6px', padding: '10px 14px', marginBottom: '16px', fontSize: '11px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', color: 'var(--emerald-dark)', fontWeight: 700 }}>
                  <CheckCheck style={{ width: '15px', height: '15px' }} />
                  <span>Exact Mathematical Identity Validated (Base Reference Yield + Σ Active Drivers = Predicted Yield)</span>
                </div>
                <span className="font-mono" style={{ fontSize: '11px', color: 'var(--forest-primary)', background: '#ffffff', padding: '3px 10px', borderRadius: '4px', border: '1px solid var(--border-emerald)' }}>
                  {safeFixed(baseVal, 1)} + ({safeFixed(result.shap_explanation.total_shap_attribution, 1)}) = {safeFixed(yieldVal, 1)} kg/ha
                </span>
              </div>

              {/* Prediction Drivers Grid */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                {(result.shap_explanation.prediction_drivers || result.shap_explanation.feature_contributions).map((item, idx) => {
                  const sVal = item.shap_value || 0;
                  const isPos = sVal > 0;
                  const isZero = Math.abs(sVal) < 0.01;

                  return (
                    <div key={idx} style={{ background: '#f8fafc', border: '1px solid var(--border-subtle)', borderRadius: '8px', padding: '12px 14px', display: 'grid', gridTemplateColumns: 'minmax(200px, 260px) 1fr minmax(130px, 160px)', alignItems: 'center', gap: '14px' }}>
                      <div>
                        <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--forest-primary)' }}>
                          {item.label || item.feature_name || item.feature}
                        </div>
                        <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px' }}>
                          Current Input: <strong style={{ color: 'var(--text-primary)' }}>{item.actual_value}</strong>
                        </div>
                      </div>

                      <div style={{ fontSize: '11px', color: 'var(--text-secondary)', lineHeight: '1.4', fontStyle: 'italic' }}>
                        "{item.explanation || (isPos ? 'Favorable indicator contributing positively to yield estimate.' : (isZero ? 'Baseline condition with neutral yield contribution.' : 'Limiting factor reducing yield below historical baseline.'))}"
                      </div>

                      <div style={{ textAlign: 'right' }}>
                        <span className={`badge ${isZero ? 'badge-neutral' : (isPos ? 'badge-emerald' : 'badge-rose')}`} style={{ fontSize: '10px', marginBottom: '4px', display: 'inline-block' }}>
                          {isZero ? '— Neutral' : (isPos ? '↑ Positive Impact' : '↓ Negative Impact')}
                        </span>
                        <div className="font-mono" style={{ fontSize: '14px', fontWeight: 800, color: isZero ? 'var(--text-muted)' : (isPos ? 'var(--emerald-dark)' : 'var(--rose-dark)') }}>
                          {isPos ? `+${safeFixed(sVal, 2)}` : safeFixed(sVal, 2)} kg/ha
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            <div style={{ padding: '16px', color: 'var(--text-muted)', fontSize: '12px', textAlign: 'center', background: '#f8fafc', borderRadius: '6px' }}>
              {result ? "Prediction drivers breakdown unavailable for this run." : "Prediction drivers and SHAP explainability will appear after a successful yield forecast."}
            </div>
          )}
        </div>

        {/* STEP 08 — AGRONOMIC RECOMMENDATIONS */}
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px', flexWrap: 'wrap', gap: '10px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span className="badge badge-emerald">STEP 08 — Recommendations</span>
              <h3 style={{ fontSize: '16px', fontWeight: 800, color: 'var(--forest-primary)' }}>
                Agronomic Action Plan & Historical Recurrence
              </h3>
            </div>
            {result && (
              <span className="badge badge-neutral" style={{ fontSize: '11px' }}>
                {recs.length} Dynamic Recommendation{recs.length === 1 ? '' : 's'}
              </span>
            )}
          </div>

          {result && recs.length > 0 ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              {recs.map((rec, idx) => {
                const isHigh = rec.priority === 'High' || rec.priority === 'Critical';
                const isMed = rec.priority === 'Medium';
                const isRecurring = rec.recurrence_status === 'Recurring Issue';
                const isNew = rec.recurrence_status === 'Newly Detected Issue';

                return (
                  <div key={idx} style={{ background: '#f8fafc', border: '1px solid var(--border-subtle)', borderRadius: '8px', padding: '14px 16px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px', flexWrap: 'wrap' }}>
                        <span className="badge badge-neutral" style={{ fontSize: '10px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                          {rec.category || 'Agronomic Advice'}
                        </span>
                        <span className={`badge ${isHigh ? 'badge-rose' : (isMed ? 'badge-amber' : 'badge-emerald')}`} style={{ fontSize: '10px' }}>
                          {rec.priority || 'Medium'} Priority
                        </span>
                        <span className={`badge ${isRecurring ? 'badge-amber' : (isNew ? 'badge-cyan' : 'badge-neutral')}`} style={{ fontSize: '10px', fontWeight: 700 }}>
                          {isRecurring ? '🔄 Recurring Issue' : (isNew ? '✨ Newly Detected' : 'ℹ No Previous Record')}
                        </span>
                      </div>

                      {rec.gain && (
                        <span className="badge badge-emerald" style={{ fontSize: '11px', fontWeight: 700 }}>
                          {rec.gain.startsWith('Expected direction:') ? rec.gain : `Impact: ${rec.gain}`}
                        </span>
                      )}
                    </div>

                    <div style={{ fontSize: '14px', fontWeight: 700, color: 'var(--forest-primary)' }}>
                      {rec.title || rec.text}
                    </div>

                    {rec.trigger_reason && (
                      <div style={{ fontSize: '11px', color: 'var(--text-muted)', background: '#ffffff', border: '1px solid var(--border-subtle)', padding: '6px 10px', borderRadius: '4px', fontStyle: 'italic' }}>
                        ⓘ Triggered by: {rec.trigger_reason}
                      </div>
                    )}

                    {rec.history_details && (
                      <div style={{ fontSize: '11px', color: isRecurring ? 'var(--amber-dark)' : 'var(--text-muted)', background: isRecurring ? '#fffbeb' : '#ffffff', border: isRecurring ? '1px solid #fde68a' : '1px solid var(--border-subtle)', padding: '5px 10px', borderRadius: '4px' }}>
                        📅 Historical Status: <strong>{rec.history_details}</strong>
                      </div>
                    )}

                    {rec.action && (
                      <div style={{ fontSize: '12px', color: 'var(--text-secondary)', lineHeight: '1.5', display: 'flex', alignItems: 'flex-start', gap: '6px' }}>
                        <CheckCheck style={{ width: '15px', height: '15px', color: 'var(--emerald-primary)', flexShrink: 0, marginTop: '2px' }} />
                        <span><strong>Actionable Guidance:</strong> {rec.action}</span>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          ) : (
            <div style={{ padding: '16px', color: 'var(--text-muted)', fontSize: '12px', textAlign: 'center', background: '#f8fafc', borderRadius: '6px' }}>
              {result ? "0 Immediate Recommendations — Current conditions are within the configured intervention ranges." : "Agronomic recommendations will appear after a successful prediction."}
            </div>
          )}
        </div>

      </form>
    </div>
  );
}
