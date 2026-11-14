const DISTRICTS = [
  'Dindigul', 'Kanyakumari', 'Madurai', 'Ramanathapuram', 
  'Sivagangai', 'The Nilgiris', 'Theni', 'Thoothukudi', 
  'Tirunelveli', 'Virudhunagar'
];

const SEASONS = ['Kharif', 'Rabi', 'Zaid'];

export function parseFilenameMetadata(filename) {
  const baseName = filename.replace(/\.[^/.]+$/, "").replace(/Copy of /gi, "").replace(/_/g, " ").trim();
  
  let district = null;
  for (const d of DISTRICTS) {
    const reg = new RegExp(`\\b${d}\\b`, 'i');
    if (reg.test(baseName)) {
      district = d;
      break;
    }
  }

  let season = null;
  for (const s of SEASONS) {
    const reg = new RegExp(`\\b${s}\\b`, 'i');
    if (reg.test(baseName)) {
      season = s;
      break;
    }
  }

  let year = null;
  const yrMatch = baseName.match(/\b(20\d\d)\b/);
  if (yrMatch) {
    year = parseInt(yrMatch[1], 10);
  }

  let band = null;
  const upper = baseName.toUpperCase();
  if (upper.includes('LST') || upper.includes('TEMP')) {
    band = 'LST_Day';
  } else if (upper.includes('RAIN') || upper.includes('PRECIP')) {
    band = 'Rainfall';
  } else if (upper.includes('EVI')) {
    band = 'EVI';
  } else if (upper.includes('NDVI')) {
    band = 'NDVI';
  }

  return { district, year, season, band, filename };
}

export function generateCanvasPreview(arr, width, height, band) {
  try {
    if (!arr || arr.length === 0) return '';
    const canvas = document.createElement('canvas');
    canvas.width = Math.min(width, 160);
    canvas.height = Math.min(height, 160);
    const ctx = canvas.getContext('2d');
    const imgData = ctx.createImageData(canvas.width, canvas.height);

    const stepX = width / canvas.width;
    const stepY = height / canvas.height;

    let min = Infinity, max = -Infinity;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!isNaN(v) && isFinite(v)) {
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }

    const range = (max - min) || 1.0;

    for (let cy = 0; cy < canvas.height; cy++) {
      for (let cx = 0; cx < canvas.width; cx++) {
        const ox = Math.floor(cx * stepX);
        const oy = Math.floor(cy * stepY);
        const idx = oy * width + ox;
        const val = arr[idx];

        const pixelIdx = (cy * canvas.width + cx) * 4;

        if (isNaN(val) || !isFinite(val)) {
          imgData.data[pixelIdx] = 11;
          imgData.data[pixelIdx + 1] = 15;
          imgData.data[pixelIdx + 2] = 23;
          imgData.data[pixelIdx + 3] = 255;
        } else {
          const norm = Math.max(0, Math.min(1, (val - min) / range));
          if (band === 'NDVI' || band === 'EVI') {
            imgData.data[pixelIdx] = Math.floor((1 - norm) * 200 + 40);
            imgData.data[pixelIdx + 1] = Math.floor(norm * 200 + 55);
            imgData.data[pixelIdx + 2] = 40;
          } else if (band === 'LST_Day') {
            imgData.data[pixelIdx] = Math.floor(norm * 240 + 15);
            imgData.data[pixelIdx + 1] = Math.floor(norm * 140 + 20);
            imgData.data[pixelIdx + 2] = Math.floor((1 - norm) * 180 + 30);
          } else {
            imgData.data[pixelIdx] = Math.floor((1 - norm) * 60 + 20);
            imgData.data[pixelIdx + 1] = Math.floor(norm * 150 + 80);
            imgData.data[pixelIdx + 2] = Math.floor(norm * 200 + 55);
          }
          imgData.data[pixelIdx + 3] = 255;
        }
      }
    }

    ctx.putImageData(imgData, 0, 0);
    return canvas.toDataURL('image/png');
  } catch (err) {
    console.warn('[Canvas Preview Warning]', err);
    return '';
  }
}
