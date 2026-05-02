import torch
from torch_geometric.loader import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import json
import os
import yaml
import matplotlib.pyplot as plt
import seaborn as sns

# 0. PASTIIN FOLDER METRICS ADA
os.makedirs('metrics', exist_ok=True)

# 1. BACA PARAMETER
with open('params.yaml', 'r') as f:
    params = yaml.safe_load(f)['train']

# 2. LOAD DATA TEST & MODEL
print("🧐 Mempersiapkan penilaian model...")
dataset = torch.load('data/processed/graph_dataset.pt', weights_only=False)

from sklearn.model_selection import train_test_split
_, test_dataset = train_test_split(dataset, test_size=0.2, random_state=42)
test_loader = DataLoader(test_dataset, batch_size=params['batch_size'], shuffle=False)

# 3. DEFINISI STRUKTUR GCN (Wajib sama persis)
from torch_geometric.nn import GCNConv, global_mean_pool
import torch.nn.functional as F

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
        x = F.dropout(x, p=0.5, training=self.training)
        return self.lin(x)

# 4. LOAD MODEL TERBAIK
model = GCN_Sentiment(hidden_channels=params['hidden_channels'])
model.load_state_dict(torch.load('models/model_gcn_terbaik.pt', weights_only=True))
model.eval()

# 5. MULAI PENILAIAN
y_true = []
y_pred = []

with torch.no_grad():
    for data in test_loader:
        y = data.y.clone()
        if y.min() < 0: y = y + 1 # Penyesuaian label shift
        
        out = model(data.x, data.edge_index, data.batch)
        pred = out.argmax(dim=1)
        
        y_true.extend(y.tolist())
        y_pred.extend(pred.tolist())

# 6. HITUNG MATRIKS SAKTI
acc = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')

print("\n📊 HASIL EVALUASI MODEL:")
print(classification_report(y_true, y_pred, target_names=['Negatif', 'Netral', 'Positif']))

# --- FITUR TAMBAHAN: BIKIN GAMBAR CONFUSION MATRIX ---
print("🎨 Menggambar Confusion Matrix di folder metrics...")
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Negatif', 'Netral', 'Positif'], 
            yticklabels=['Negatif', 'Netral', 'Positif'])
plt.ylabel('Label Asli')
plt.xlabel('Tebakan AI Sentimen Analisis')
plt.title('Confusion Matrix Sentimen GCN')
plt.savefig('metrics/confusion_matrix.png') # <--- DISIMPEN DI SINI IDIOT!
plt.close()

# 7. SIMPEN KE JSON & TXT
metrics = {
    "accuracy": acc,
    "f1_score": f1,
    "precision": precision,
    "recall": recall
}

with open('scores.json', 'w') as f:
    json.dump(metrics, f, indent=4)

# Simpan report teks ke metrics juga biar lengkap
with open('metrics/classification_report.txt', 'w') as f:
    f.write(classification_report(y_true, y_pred, target_names=['Negatif', 'Netral', 'Positif']))

print("\n✅ SKOR BERHASIL DISIMPAN!")
print("📁 Cek folder 'metrics/' buat liat gambar tabelnya!")