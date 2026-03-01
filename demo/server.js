const express = require('express');
const path = require('path');
const { createProxyMiddleware } = require('http-proxy-middleware');

const app = express();
const PORT = 3000;
const API_PORT = 8000;

// Serve static files
app.use(express.static(path.join(__dirname, 'public')));

// Serve result images (MIP, kinetics plots)
app.use('/results', express.static(path.join(__dirname, '..', 'results')));

// Proxy API calls to FastAPI backend
app.use('/api', createProxyMiddleware({
    target: `http://localhost:${API_PORT}`,
    changeOrigin: true,
    pathRewrite: { '^/api': '' },
    onError: (err, req, res) => {
        res.status(502).json({
            error: 'Backend not available',
            detail: 'FastAPI server is not running. Start it with: python -m radassist.api'
        });
    }
}));

app.listen(PORT, () => {
    console.log(`\n  🫁  RadAssist Demo running at:`);
    console.log(`     http://localhost:${PORT}`);
    console.log(`     API proxy → http://localhost:${API_PORT}\n`);
});
