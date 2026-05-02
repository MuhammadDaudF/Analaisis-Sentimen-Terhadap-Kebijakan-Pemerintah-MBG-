import torch
import pandas as pd
import re
import os
import yaml
import emoji
from tqdm import tqdm # Biar ada loading bar cakep
from transformers import AutoTokenizer, AutoModel
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data, Batch

# Cek apakah ada GPU (NVIDIA) atau cuma CPU kentang
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔮 Memulai Sentimen AI Aktif di: {device}")

# Bikin folder buat output
os.makedirs('data/processed', exist_ok=True)
os.makedirs('data/external', exist_ok=True)

# ==========================================
# 1. BACA PARAMETER & KAMUS SLANG
# ==========================================
with open('params.yaml', 'r') as f:
    params_all = yaml.safe_load(f)
# ==========================================
# 1. BACA PARAMETER & KAMUS SLANG
# ==========================================
with open('params.yaml', 'r') as f:
    params_all = yaml.safe_load(f)

# Pake fungsi .get() biar kalo kaga ada key-nya, kaga error (pake nilai default)
params_train = params_all.get('train', {'hidden_channels': 64})
params_cleaning = params_all.get('cleaning', {'max_words': 50}) # Default 50 kata
params_crawling = params_all.get('crawling', {'keyword_singkatan': 'yg', 'keyword_asli': 'yang'})

max_words = params_cleaning.get('max_words', 50) 
input_singkatan = params_crawling.get('keyword_singkatan', 'yg')
input_asli = params_crawling.get('keyword_asli', 'yang')

path_kamus = 'data/external/kamus_alay.csv'
url_kamus = 'https://raw.githubusercontent.com/nasalsabila/kamus-alay/master/colloquial-indonesian-lexicon.csv'

if not os.path.exists(path_kamus):
    print("🌐 Download kamus alay bentar...")
    pd.read_csv(url_kamus).to_csv(path_kamus, index=False)
df_kamus = pd.read_csv(path_kamus)
slang_dict = {**dict(zip(df_kamus['slang'], df_kamus['formal'])), 
              params_all['crawling']['keyword_singkatan']: params_all['crawling']['keyword_asli']}

def clean_text(text):
    if not isinstance(text, str) or text.strip() == "": return ""
    text = emoji.replace_emoji(text, replace='')
    text = re.sub(r'https?://\S+|www\.\S+|<.*?>|@\w+|#\w+|[^a-zA-Z\s]', ' ', text.lower())
    words = [slang_dict.get(w, w) for w in text.split()][:max_words]
    return " ".join(words).strip()

# ==========================================
# 2. LOAD INDOBERT (OTAK BAHASA)
# ==========================================
print("🧠 Memanggil IndoBERT ke dalam program...")
tokenizer = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
indobert_model = AutoModel.from_pretrained("indobenchmark/indobert-base-p1").to(device)
indobert_model.eval()

def teks_ke_graph(teks_bersih):
    inputs = tokenizer(teks_bersih, return_tensors="pt", truncation=True, max_length=128).to(device)
    
    with torch.no_grad():
        outputs = indobert_model(**inputs)
        x = outputs.last_hidden_state.squeeze(0) # Shape: [n_tokens, 768]

    jml_tokens = x.shape[0]
    edges = []
    for i in range(jml_tokens - 1):
        edges.append([i, i+1])
        edges.append([i+1, i])
        
    if not edges: edges = [[0, 0]]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous().to(device)
    
    return Data(x=x, edge_index=edge_index)

# ==========================================
# 3. STRUKTUR GCN & LOAD MODEL JUARA
# ==========================================
class GCN_Sentiment(torch.nn.Module):
    def __init__(self, hidden_channels):
        super(GCN_Sentiment, self).__init__()
        self.conv1 = GCNConv(768, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.lin = torch.nn.Linear(hidden_channels, 3)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = global_mean_pool(x, batch)
        return self.lin(x)

print("⚙️ Meload Model GCN...")
model = GCN_Sentiment(hidden_channels=params_train['hidden_channels']).to(device)
model.load_state_dict(torch.load('models/model_gcn_terbaik.pt', map_location=device, weights_only=True))
model.eval()

# ==========================================
# 4. FUNGSI PREDIKSI (SANG DUKUN)
# ==========================================
def tebak_sentimen(teks):
    teks_bersih = clean_text(teks)
    if not teks_bersih: return teks_bersih, "Kosong/Aneh"
    
    try:
        graph_data = teks_ke_graph(teks_bersih)
        batch_idx = torch.zeros(graph_data.x.shape[0], dtype=torch.long).to(device)
        
        with torch.no_grad():
            out = model(graph_data.x, graph_data.edge_index, batch_idx)
            prediksi = out.argmax(dim=1).item()
            
        label_map = {0: "Negatif", 1: "Netral", 2: "Positif"}
        return teks_bersih, label_map[prediksi]
    except Exception as e:
        return teks_bersih, f"Error: {e}"

# ==========================================
# 5. EKSEKUSI CSV DENGAN LOADING BAR
# ==========================================
if __name__ == "__main__":
    input_file = 'data/raw/youtube_mbg_sentimen_raw.csv'
    output_file = 'data/processed/hasil_prediksi_full.xlsx'
    
    if not os.path.exists(input_file):
        print(f"❌ File {input_file} KAGA ADA KING! Cek lagi folder!")
        exit(1)
        
    df = pd.read_csv(input_file)
    print(f"\n🚀 Memulai memproses {len(df)} data komentar...")
    
    tqdm.pandas(desc="⏳ Lagi nebak") # Integrasi pandas sama tqdm
    
    # Proses nebak sentimen (Pake progress bar)
    hasil = [tebak_sentimen(teks) for teks in tqdm(df['text'], desc="Proses Data")]
    
    # Pecah hasil (teks_bersih, sentimen)
    df['text_cleaned'] = [h[0] for h in hasil]
    df['sentiment_prediction'] = [h[1] for h in hasil]
    
    # Simpan ke Excel
    df.to_excel(output_file, index=False)
    
    print(f"\n" + "="*50)
    print(f"✅ Program Selesai! Total: {len(df)} data.")
    print(f"📊 Hasil Excel: {output_file}")
    print("="*50)