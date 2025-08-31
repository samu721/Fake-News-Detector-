document.addEventListener('DOMContentLoaded', function() {
    const checkBtn = document.getElementById('check-btn');
    const newsText = document.getElementById('news-text');
    const resultDiv = document.getElementById('result');
    const predictionText = document.getElementById('prediction-text');
    const confidenceText = document.getElementById('confidence-text');

    checkBtn.addEventListener('click', analyzeNews);

    // Also allow Enter key to trigger analysis (with Shift+Enter for new lines)
    newsText.addEventListener('keydown', function(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            analyzeNews();
        }
    });

    function analyzeNews() {
        const title = document.getElementById('news-title').value.trim();
        const text = document.getElementById('news-text').value.trim();
    
        fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ title: title, text: text })
        })
        .then(response => response.json())
        .then(data => {
            let sourceNote = data.source === 'title' ? 
                '(Based on headline only)' : '(Based on full article)';
            document.getElementById('source-note').textContent = sourceNote;
            displayResult(data);
        });
    }

    function displayResult(data) {
        resultDiv.classList.remove('hidden', 'fake', 'real');
        
        if (data.prediction === 'Fake') {
            resultDiv.classList.add('fake');
            predictionText.textContent = 'This news appears to be FAKE';
        } else {
            resultDiv.classList.add('real');
            predictionText.textContent = 'This news appears to be REAL';
        }
        
        // Format confidence score
        const confidence = Math.abs(data.confidence).toFixed(2);
        confidenceText.textContent = `Confidence score: ${confidence}`;
        
        // Scroll to result
        resultDiv.scrollIntoView({ behavior: 'smooth' });
    }
});