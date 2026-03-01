const express = require('express');
const path = require('path');
const app = express();
const PORT = 3001;

// Serve real.html at root — BEFORE static middleware
app.get('/', (req, res) => {
    res.sendFile(path.join(__dirname, 'public', 'real.html'));
});

// Static assets (CSS, JS, images) but NOT index.html
app.use(express.static(path.join(__dirname, 'public'), { index: false }));

app.listen(PORT, () => {
    console.log(`RadAssist REAL DATA dashboard: http://localhost:${PORT}`);
});
