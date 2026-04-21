import { useState, useRef, useCallback } from 'react'

const STEPS = [
  {
    name: 'Load & Decode Image',
    desc: 'Read pixel data and prepare the image buffer for processing.',
    icon: '📂',
  },
  {
    name: 'Convert BGR → LAB',
    desc: 'Transform the image from BGR color space to CIELAB (Lightness + Color channels).',
    icon: '🔄',
  },
  {
    name: 'Extract L Channel',
    desc: 'Isolate the Lightness channel (L) — the grayscale component — at 224×224.',
    icon: '🔍',
  },
  {
    name: 'Neural Network Forward Pass',
    desc: 'Feed L into the Zhang et al. Caffe model to predict ab color channels across 313 color bins.',
    icon: '🧠',
  },
  {
    name: 'Reconstruct Full Image',
    desc: 'Merge predicted ab channels with the original L channel to form a complete LAB image.',
    icon: '🔗',
  },
  {
    name: 'Convert LAB → BGR + Clip',
    desc: 'Final color space conversion, value clipping [0,1], and encoding to 8-bit JPEG.',
    icon: '🎨',
  },
]

const STEP_DURATIONS = [400, 500, 600, 1800, 500, 400]

export default function App() {
  const [originalFile, setOriginalFile] = useState(null)
  const [originalURL, setOriginalURL] = useState(null)
  const [colorizedURL, setColorizedURL] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const [processing, setProcessing] = useState(false)
  const [stepStatus, setStepStatus] = useState(STEPS.map(() => 'pending'))
  const [error, setError] = useState(null)
  const fileInputRef = useRef(null)

  const resetState = () => {
    setColorizedURL(null)
    setError(null)
    setStepStatus(STEPS.map(() => 'pending'))
  }

  const handleFile = (file) => {
    if (!file || !file.type.startsWith('image/')) {
      setError('Please upload a valid image file (JPG, PNG, WebP).')
      return
    }
    resetState()
    setOriginalFile(file)
    setOriginalURL(URL.createObjectURL(file))
  }

  const onInputChange = (e) => {
    if (e.target.files[0]) handleFile(e.target.files[0])
  }

  const onDrop = useCallback((e) => {
    e.preventDefault()
    setIsDragging(false)
    const file = e.dataTransfer.files[0]
    handleFile(file)
  }, [])

  const onDragOver = (e) => { e.preventDefault(); setIsDragging(true) }
  const onDragLeave = () => setIsDragging(false)

  const animateSteps = async () => {
    for (let i = 0; i < STEPS.length; i++) {
      setStepStatus(prev => prev.map((s, idx) =>
        idx === i ? 'active' : idx < i ? 'done' : 'pending'
      ))
      await new Promise(r => setTimeout(r, STEP_DURATIONS[i]))
    }
    setStepStatus(STEPS.map(() => 'done'))
  }

  const colorize = async () => {
    if (!originalFile) return
    setProcessing(true)
    setError(null)
    setColorizedURL(null)
    setStepStatus(STEPS.map(() => 'pending'))

    const formData = new FormData()
    formData.append('file', originalFile)

    const [, result] = await Promise.all([
      animateSteps(),
      fetch('http://127.0.0.1:8000/colorize', { method: 'POST', body: formData })
        .then(async res => {
          if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: 'Server error' }))
            throw new Error(err.detail || 'Colorization failed')
          }
          return res.blob()
        })
        .catch(e => { throw e }),
    ])

    const url = URL.createObjectURL(result)
    setColorizedURL(url)
    setProcessing(false)
  }

  const downloadImage = () => {
    if (!colorizedURL) return
    const a = document.createElement('a')
    a.href = colorizedURL
    a.download = 'colorized.jpg'
    a.click()
  }

  const resetAll = () => {
    setOriginalFile(null)
    setOriginalURL(null)
    resetState()
    setProcessing(false)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  return (
    <>
      <div className="bg-noise" />
      <div className="app">

        {/* HEADER */}
        <header className="header">
          <div className="header-eyebrow">
            <span>🎨</span> Deep Learning · Image Colorization
          </div>
          <h1>Bring Black &amp; White<br />Photos to Life</h1>
          <p>
            Upload a grayscale image and watch our Zhang et al. neural network
            predict vibrant colors in real time.
          </p>
        </header>

        {/* UPLOAD ZONE */}
        {!originalFile && (
          <div
            id="upload-dropzone"
            className={`upload-zone ${isDragging ? 'drag-over' : ''}`}
            onClick={() => fileInputRef.current?.click()}
            onDrop={onDrop}
            onDragOver={onDragOver}
            onDragLeave={onDragLeave}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={onInputChange}
              id="file-input"
            />
            <div className="upload-icon">📁</div>
            <h3>Drop your image here</h3>
            <p>or click to browse from your device</p>
            <div className="hint">Supports JPG · PNG · WebP</div>
          </div>
        )}

        {/* ERROR */}
        {error && (
          <div className="error-bar">
            <span>⚠️</span> {error}
          </div>
        )}

        {/* PROCESS SECTION */}
        {originalFile && (
          <div className="process-section">

            {/* STEPS SIDEBAR */}
            <aside className="steps-panel">
              <div className="steps-panel-header">
                <span>⚙</span> Pipeline Steps
              </div>
              {STEPS.map((step, i) => (
                <div key={i} className={`step-item status-${stepStatus[i]}`}>
                  <div className="step-num">
                    {stepStatus[i] === 'done' ? '✓' : i + 1}
                  </div>
                  <div className="step-info">
                    <div className="step-name">{step.icon} {step.name}</div>
                    <div className="step-desc">{step.desc}</div>
                  </div>
                </div>
              ))}
            </aside>

            {/* IMAGES + ACTIONS */}
            <div className="result-panel">
              <div className="image-grid">

                {/* ORIGINAL */}
                <div className="image-card">
                  <div className="image-card-header">
                    <div className="image-card-label">📷 Original</div>
                    <span className="badge badge-gray">Grayscale</span>
                  </div>
                  <img src={originalURL} alt="Original grayscale" />
                </div>

                {/* COLORIZED */}
                <div className="image-card">
                  <div className="image-card-header">
                    <div className="image-card-label">🎨 Colorized</div>
                    <span className={`badge ${colorizedURL ? 'badge-green' : 'badge-blue'}`}>
                      {colorizedURL ? 'Complete' : processing ? 'Processing…' : 'Awaiting'}
                    </span>
                  </div>
                  {colorizedURL ? (
                    <img src={colorizedURL} alt="Colorized result" />
                  ) : processing ? (
                    <div className="processing-overlay">
                      <div className="spinner" />
                      <div className="processing-text">Running neural network…</div>
                      <div className="processing-sub">Zhang et al. 2016 model</div>
                    </div>
                  ) : (
                    <div className="image-placeholder">
                      <div className="ph-icon">🖼️</div>
                      <span>Result will appear here</span>
                    </div>
                  )}
                </div>
              </div>

              {/* ACTION BAR */}
              <div className="action-bar">
                {!processing && !colorizedURL && (
                  <button id="colorize-btn" className="btn btn-primary" onClick={colorize}>
                    🚀 Colorize Image
                  </button>
                )}
                {colorizedURL && (
                  <>
                    <button id="download-btn" className="btn btn-primary" onClick={downloadImage}>
                      ⬇ Download Result
                    </button>
                    <button id="colorize-again-btn" className="btn btn-outline" onClick={colorize}>
                      🔁 Colorize Again
                    </button>
                  </>
                )}
                <button id="reset-btn" className="btn btn-outline" onClick={resetAll}>
                  ✕ New Image
                </button>
              </div>
            </div>
          </div>
        )}

        {/* TECH PILLS */}
        <div className="tech-bar">
          {['OpenCV DNN', 'Caffe Model', 'Zhang et al. 2016', 'CIELAB Color Space',
            'FastAPI', 'React 18', 'Vite 4'].map(t => (
            <span key={t} className="tech-pill">{t}</span>
          ))}
        </div>

      </div>
    </>
  )
}
