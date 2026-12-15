import { useEffect, useMemo, useState } from "react";

function Dashboard({ user, onLogout }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeNav, setActiveNav] = useState("Dashboard");
  const [history, setHistory] = useState(() => {
    try {
      const savedHistory = localStorage.getItem("predictionHistory");
      return savedHistory ? JSON.parse(savedHistory) : [];
    } catch (loadError) {
      console.error("Unable to load prediction history:", loadError);
      return [];
    }
  });

  useEffect(() => {
    localStorage.setItem("predictionHistory", JSON.stringify(history));
  }, [history]);

  const classNames = {
    AKIEC: "Actinic Keratosis",
    BCC: "Basal Cell Carcinoma",
    BKL: "Benign Keratosis",
    DF: "Dermatofibroma",
    MEL: "Melanoma",
    NV: "Melanocytic Nevus",
    VASC: "Vascular Lesion",
  };

  const latestConfidence = history.length ? history[0].confidence : null;
  const recentCounts = useMemo(() => {
    const counts = {};
    history.forEach((item) => {
      counts[item.classCode] = (counts[item.classCode] || 0) + 1;
    });
    return counts;
  }, [history]);

  const navigate = (label, target) => {
    setActiveNav(label);
    if (target) document.getElementById(target)?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const applySelectedFile = (file) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image file.");
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      setError("Please select an image smaller than 5 MB.");
      return;
    }
    setSelectedFile(file);
    setResult(null);
    setError("");
    setPreview(URL.createObjectURL(file));
  };

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    applySelectedFile(file);
    // Allows selecting the same image again after changing or removing it.
    event.target.value = "";
  };

  const handleDrop = (event) => {
    event.preventDefault();
    const file = event.dataTransfer.files?.[0];
    applySelectedFile(file);
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setError("Please select a skin image first.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    const formData = new FormData();
    formData.append("file", selectedFile);
    try {
      const response = await fetch("https://ai-skin-disease-detection-system-lu8n.onrender.com/predict", { method: "POST", body: formData });
      if (!response.ok) throw new Error("Prediction failed.");
      const data = await response.json();
      setResult(data);
      const historyItem = {
        id: Date.now(), fileName: selectedFile.name, disease: data.disease,
        classCode: data.class_code, confidence: data.confidence, date: new Date().toLocaleString(),
      };
      setHistory((previous) => [historyItem, ...previous]);
    } catch (requestError) {
      console.error("Prediction error:", requestError);
      setError("Unable to connect to the AI server. Make sure FastAPI is running on port 8000.");
    } finally {
      setLoading(false);
    }
  };

  const clearHistory = () => {
    localStorage.removeItem("predictionHistory");
    setHistory([]);
  };

  const removeHistoryItem = (id) => setHistory((previous) => previous.filter((item) => item.id !== id));

  const navItems = [
    ["Dashboard", "⌂", "top"],
    ["Detect Skin Disease", "◉", "scanner"],
    ["History", "▤", "history"],
    ["Health Tips", "♡", "tips"],
    ["About", "ⓘ", "about"],
  ];

  return (
    <div className="skin-dashboard" id="top">
      <aside className="skin-sidebar">
        <div className="skin-brand">
          <div className="brand-mark">✿</div>
          <div className="brand-name">SkinCare <span>AI</span></div>
          <small>Detect · Analyze · Care</small>
        </div>
        <nav className="skin-nav" aria-label="Main navigation">
          {navItems.map(([label, icon, target]) => (
            <button key={label} className={activeNav === label ? "nav-item active" : "nav-item"}
              onClick={() => navigate(label, target)}>
              <span className="nav-icon">{icon}</span>{label}
            </button>
          ))}
        </nav>
        <div className="sidebar-wellness">
          <div className="wellness-icon">✚</div>
          <strong>Healthy Skin,<br />Happy You!</strong>
          <p>AI-powered detection for better skin health.</p>
          <div className="wellness-wave" />
        </div>
        <button className="sidebar-logout" onClick={onLogout}>↪ <span>Logout</span></button>
      </aside>

      <main className="skin-main">
        <header className="skin-topbar">
          <div className="search-pill"><span>⌕</span><input aria-label="Search" placeholder="Search scans, conditions..." /></div>
          <div className="topbar-actions">
            <button className="notification-button" aria-label="Notifications">♧<i /></button>
            <div className="profile-chip"><div className="avatar">{(user?.name || user?.email || "U").charAt(0).toUpperCase()}</div>
              <div><strong>{user?.name || user?.email || "User"}</strong><small>Member</small></div>
              <span className="profile-chevron">⌄</span>
            </div>
          </div>
        </header>

        <section className="welcome-row">
          <div><p className="eyebrow">YOUR PERSONAL SKIN HEALTH SPACE</p>
            <h1>Welcome Back, {user?.name || "there"}! <span>✦</span></h1>
            <p className="welcome-subtitle">AI-powered skin image analysis for a healthier tomorrow.</p>
          </div>
          <div className="safety-banner"><div className="safety-symbol">＋</div><div><strong>Stay Safe. Check Your Skin</strong><span>Regularly and track any changes.</span></div><span className="banner-spark">✧</span></div>
        </section>

        <section className="metric-grid" aria-label="Scan overview">
          <article className="metric-card metric-blue"><div className="metric-icon">▣</div><div><strong>{history.length.toLocaleString()}</strong><span>Total Scans</span></div><small>Saved on this device</small></article>
          <article className="metric-card metric-purple"><div className="metric-icon">✦</div><div><strong>7</strong><span>AI Classes</span></div><small>Model categories</small></article>
          <article className="metric-card metric-green"><div className="metric-icon">♡</div><div><strong>{latestConfidence !== null ? `${latestConfidence}%` : "—"}</strong><span>Latest Confidence</span></div><small>{latestConfidence !== null ? "Most recent scan" : "No scan yet"}</small></article>
          <article className="metric-card metric-orange"><div className="metric-icon">◷</div><div><strong>{history.length ? "Active" : "Ready"}</strong><span>Analysis Status</span></div><small>AI service interface</small></article>
        </section>

        <section className="content-grid">
          <article className="panel scan-panel" id="scanner">
            <div className="panel-heading"><div><span className="section-kicker">AI WORKSPACE</span><h2>Detect Skin Disease</h2><p>Upload an image or use a clear skin photo for analysis.</p></div><span className="live-status"><i /> Ready to analyze</span></div>
            <input id="skin-image-input" className="skin-image-input" type="file" accept="image/*" onChange={handleFileChange} />
            <div className="scan-workspace">
              <div className="dropzone" onDragOver={(event) => event.preventDefault()} onDrop={handleDrop}>
                <label htmlFor="skin-image-input" className="upload-label">
                  <span className="cloud-icon">⇧</span>
                  <strong>Drag &amp; drop your image here</strong>
                  <span>or</span>
                  <b>▣ &nbsp; Choose Image</b>
                  <small>Upload another image anytime · JPG, JPEG, PNG · Max 5MB</small>
                </label>
              </div>
              <div className="scan-divider"><span>OR</span></div>
              {preview ? <div className="scan-preview-card selected-preview">
                <img src={preview} alt="Selected skin image ready for analysis" />
                <div className="preview-caption">
                  <span><i className="success-dot" /> Image selected{selectedFile ? ` · ${selectedFile.name}` : ""}</span>
                </div>
              </div> : <div className="scan-preview-card empty-preview">
                <div className="preview-placeholder"><span>◉</span><strong>Image preview</strong><small>Your selected image will appear here.</small></div>
                <div className="preview-caption">Waiting for image</div>
              </div>}
            </div>
            <button className="analyze-button" onClick={handlePredict} disabled={loading}>{loading ? "Analyzing image..." : "⌕  Analyze Image"}<span>→</span></button>
            {error && <div className="dashboard-error">{error}</div>}
            <p className="privacy-note">ⓘ &nbsp; For best results, use a sharp, well-lit image. This tool is for educational support, not a medical diagnosis.</p>
          </article>

          <article className="panel statistics-panel">
            <div className="panel-heading compact"><div><span className="section-kicker">YOUR ACTIVITY</span><h2>Detection Statistics</h2></div><span className="period-pill">All time⌄</span></div>
            {history.length ? <>
              <div className="stats-content"><div className="donut-chart" style={{ "--donut-value": `${Math.min(history.length * 12, 100)}%` }}><div><strong>{history.length}</strong><small>Scans</small></div></div>
                <div className="legend-list">{Object.entries(recentCounts).slice(0, 5).map(([code, count], index) => <div className="legend-row" key={code}><i className={`legend-dot dot-${index}`} /><span>{classNames[code] || code}</span><b>{count}</b></div>)}</div></div>
              <div className="stats-footnote">Distribution based on your saved prediction history.</div>
            </> : <div className="empty-stats"><div className="empty-chart-icon">⌁</div><strong>Your scan statistics will appear here</strong><span>Complete your first image analysis to start tracking results.</span></div>}
          </article>
        </section>

        {result && <section className="panel result-panel" id="result">
          <div className="panel-heading"><div><span className="section-kicker">ANALYSIS OUTPUT</span><h2>Prediction Result</h2><p>AI model output for the uploaded image.</p></div><span className="live-status"><i /> Analysis complete</span></div>
          <div className="result-layout">
            {preview && <img src={preview} alt="Analyzed skin" className="result-image" />}
            <div className="result-summary"><span className="result-label">Predicted condition</span><h3>{result.disease}</h3><p>Class code: {result.class_code}</p><div className="confidence-track"><span style={{ width: `${Math.max(0, Math.min(100, Number(result.confidence) || 0))}%` }} /></div><strong>{result.confidence}% confidence</strong></div>
            <div className="result-detail"><strong>Cause / Information</strong><p>{result.cause}</p><strong>Precaution</strong><p>{result.precaution}</p></div>
          </div>
          {result.probabilities && <div className="probability-grid"><h3>Class probability analysis</h3>{Object.entries(result.probabilities).sort((a,b) => b[1]-a[1]).map(([code, probability]) => <div className="probability-item" key={code}><div><span>{classNames[code] || code}</span><b>{probability}%</b></div><div className="probability-track"><i style={{ width: `${probability}%` }} /></div></div>)}</div>}
          <p className="medical-disclaimer">This prediction is not a confirmed diagnosis. Consult a qualified dermatologist for medical assessment.</p>
        </section>}

        <section className="bottom-grid">
          <article className="panel diseases-panel" id="about"><div className="panel-heading compact"><div><span className="section-kicker">MODEL COVERAGE</span><h2>Common Skin Conditions</h2></div><span className="view-all">7 classes</span></div>
            <div className="disease-list">{[["AKIEC","Actinic Keratosis","AK"],["BCC","Basal Cell Carcinoma","BC"],["BKL","Benign Keratosis","BK"],["DF","Dermatofibroma","DF"],["MEL","Melanoma","ME"],["NV","Melanocytic Nevus","NV"],["VASC","Vascular Lesion","VA"]].map(([code,name,short]) => <div className="disease-chip" key={code}><span>{short}</span><strong>{name}</strong><small>{recentCounts[code] || 0} scans</small></div>)}</div>
          </article>
          <article className="panel tips-panel" id="tips"><div className="panel-heading compact"><div><span className="section-kicker">DAILY ROUTINE</span><h2>Skin Care Tips</h2></div><span className="tips-icon">✧</span></div>
            <ul><li>Keep your skin clean and moisturized.</li><li>Use broad-spectrum sunscreen regularly.</li><li>Avoid harsh products that irritate your skin.</li><li>Consult a dermatologist if a spot changes.</li></ul>
          </article>
        </section>

        <section className="panel history-panel" id="history"><div className="panel-heading compact"><div><span className="section-kicker">RECENT ACTIVITY</span><h2>Scan History</h2></div>{history.length > 0 && <button className="clear-history-button" onClick={clearHistory}>Clear history</button>}</div>
          {history.length === 0 ? <div className="history-empty">No saved predictions yet. Your completed scans will be listed here.</div> : <div className="history-table-wrap"><table className="history-table"><thead><tr><th>Condition</th><th>File</th><th>Class</th><th>Confidence</th><th>Date</th><th /></tr></thead><tbody>{history.map((item) => <tr key={item.id}><td><strong>{item.disease}</strong></td><td>{item.fileName}</td><td><span className="class-pill">{item.classCode}</span></td><td>{item.confidence}%</td><td>{item.date}</td><td><button className="remove-history-button" onClick={() => removeHistoryItem(item.id)} aria-label={`Remove ${item.fileName}`}>×</button></td></tr>)}</tbody></table></div>}
        </section>
        <footer className="dashboard-footer">SkinCare AI <span>·</span> AI-assisted skin image classification <span>·</span> Not a substitute for professional medical advice.</footer>
      </main>
    </div>
  );
}

export default Dashboard;
