import base64 # Graph image ko base64 string mein convert karne ke liye (frontend pe show)
import io
import string # Punctuation remove karne ke liye (., !? etc.)
from collections import Counter  # Emotions ki count karne ke liye (dictionary banao)
import matplotlib.pyplot as plt 
from flask import Flask, request, jsonify  # Web server
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
nltk.download('vader_lexicon', quiet=True) # NLTK VADER model download

app = Flask(__name__) # Flask app initialize

# emotions.txt file sa  word:emotion mapping load karo 
emotions_dict = {}
with open('emotions.txt', 'r') as f: # File open karo
    for line in f:  # Har line padho
        clear_line = line.replace("\n", '').replace(",", '').replace("'", '').strip() # Clean: newlines, commas, quotes hatana
        if ':' in clear_line:
            word, emotion = clear_line.split(':')
            emotions_dict[word] = emotion
# Common stop words list (meaningless words like 'the', 'is', 'and')
stop_words = ["i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself",
              "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself",
              "they", "them", "their", "theirs", "themselves", "what", "which", "who", "whom", "this", "that", "these",
              "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do",
              "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while",
              "of", "at", "by", "for", "with", "about", "against", "between", "into", "through", "during", "before",
              "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again",
              "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", "both", "each",
              "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
              "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"]

def analyze_text(text):  #Text ko process karke sentiment + emotions return karta hai ,Input: raw text string 
    #Output: dict with sentiment scores, emotions count, base64 graph
    
    lower_case = text.lower()  # Step 1: Text ko lowercase karo
    cleaned_text = lower_case.translate(str.maketrans('', '', string.punctuation))  # Step 2: Punctuation hatao
    tokenized_words = cleaned_text.split()  # Step 3: Words mein split karo
    final_words = [word for word in tokenized_words if word not in stop_words]  # Step 4: Stop words remove karo
    # Step 5: Emotions detect karo (emotions.txt se match)
    emotion_list = [emotions_dict.get(word, '') for word in final_words if word in emotions_dict] 
    emotion_counts = dict(Counter(emotion_list))
      # Step 6: VADER Sentiment Analysis
    analyzer = SentimentIntensityAnalyzer()
    score = analyzer.polarity_scores(text)
    overall = "Positive" if score['compound'] >= 0.05 else "Negative" if score['compound'] <= -0.05 else "Neutral"
    
    # Graph banao
    plt.figure(figsize=(10, 6))
    emotions = list(emotion_counts.keys())
    counts = list(emotion_counts.values())
    plt.bar(emotions, counts)
    plt.title('Emotion Analysis')
    plt.xlabel('Emotions')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    # Memory buffer mein save (disk pe nahi)
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', bbox_inches='tight')  # High quality PNG
    img_buffer.seek(0)
    img_str = base64.b64encode(img_buffer.getvalue()).decode()
    plt.close() # Memory clean 

    # Final result dict
    return {
        'sentiment': {
            'neg': round(score['neg'], 3),
            'pos': round(score['pos'], 3),
            'neu': round(score['neu'], 3),
            'compound': round(score['compound'], 3),
            'overall': overall
        },
        'emotions': emotion_counts,  # {'happy': 3, 'angry': 1}
        'graph': img_str  # Base64 image frontend pe show
    }

# FLASK API ENDPOINTS
@app.route('/analyze', methods=['POST'])
def analyze(): #Frontend se POST request aaye to text analyze karo
    data = request.json  # JSON data lo ({'text': 'user input'})
    text = data.get('text', '')  #Text extract karo
    if not text:
        return jsonify({'error': 'Text required'}), 400
    result = analyze_text(text) # Analysis karo
    return jsonify(result)  # JSON response bhejo

@app.route('/')
def index():
    return '''

    <!DOCTYPE html>
    <html>
    <head>
        <title>Sentiment Analyzer</title>
        <style>
            body { font-family: Arial; max-width: 800px; margin: 50px auto; padding: 20px; background-color:F891BB; }
            textarea { width: 100%; height: 150px; padding: 10px; border: 1px solid #ccc; border-radius: 5px; }
            button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
            button:hover { background: #0056b3; }
            #result { margin-top: 20px; padding: 20px; border: 1px solid #ddd; border-radius: 5px; }
            #graph { max-width: 100%; margin-top: 20px; }
            .sentiment { font-size: 18px; font-weight: bold; }
            .positive { color: green; } .negative { color: red; } .neutral { color: orange; }
        </style>
    </head>
    <body>
        <h1>Text Sentiment & Emotion Analyzer</h1>
        <textarea id="textInput" placeholder="Yahan apna text paste kariye..."></textarea><br><br>
        <button onclick="analyzeText()">Analyze</button>
        <div id="result"></div>
        <script>
            async function analyzeText() {
                const text = document.getElementById('textInput').value;
                if (!text) return alert('Text daaliye!');
                const res = await fetch('/analyze', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({text})
                });
                const data = await res.json();
                if (data.error) return alert(data.error);
                
                const sentiment = data.sentiment;
                const overallClass = sentiment.overall.toLowerCase();
                const emotionsHtml = Object.entries(data.emotions).map(([e,c]) => `<li>${e}: ${c}</li>`).join('');
                
                document.getElementById('result').innerHTML = `
                    <div class="sentiment ${overallClass}">${sentiment.overall}</div>
                    <p>Positive: ${sentiment.pos} | Negative: ${sentiment.neg} | Neutral: ${sentiment.neu}</p>
                    <h3>Emotions:</h3><ul>${emotionsHtml}</ul>
                    <img id="graph" src="data:image/png;base64,${data.graph}" alt="Emotion Graph">
                `;
            }
        </script>
    </body>
    </html>
    '''

# APP RUN
if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0')  # Debug mode, all IPs

