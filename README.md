# MAssist Bajaj Voice Order POC

A standalone, high-performance proof-of-concept for hands-free voice order taking. This system combines local catalog search with LLM-powered extraction to allow sales representatives to build orders using voice commands.

## 🚀 Quick Start

### 1. Prerequisites
Ensure you have Python 3.10+ installed. You will also need API keys for:
- **Sarvam AI** (for Indian language STT)
- **Deepgram** (for robust speech-to-text)
- **Groq** (for LLM-based order extraction)

### 2. Setup
Clone the repository and install dependencies:

```bash
# Navigate to the folder
cd voice_order_poc

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 3. Environment Configuration
Create a `.env` file in the root directory and add your API keys:

```text
SARVAM_API_KEY=your_key_here
DEEPGRAM_API_KEY=your_key_here
GROQ_API_KEY=your_key_here
```
*(Note: `.env` is ignored by Git to keep your credentials secure.)*

### 4. Running the Server
Start the FastAPI server with:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8010
```
- **Local Access:** [http://127.0.0.1:8010](http://127.0.0.1:8010)
- **Network Access:** Accessible via your machine's Public/Local IP on port 8010.

## 📦 Key Features
- **Voice Intelligence:** Supports Hinglish and Hindi-English mixed commands (e.g., *"Lighting ke do piece add kar do"*).
- **Premium UI:** Dark-mode "Cockpit" interface with glassmorphism aesthetics.
- **Optimized Pagination:** Uses a Prev/Next system to handle large catalogs without slowing down the browser.
- **Smart Filtering:** Prioritizes key divisions like **Lighting**, **Fans**, and **Tiles**.

## 🛠 Project Structure
- `app.py`: FastAPI backend handling logic, search, and STT integration.
- `voice_test_page.html`: The complete frontend interface and client-side logic.
- `catalog.json`: Local SKU database.
- `start.sh`: Utility script to kill existing processes and restart the server.

## 🧪 Testing
You can check the health of the system via:
```bash
curl http://127.0.0.1:8010/health
```
