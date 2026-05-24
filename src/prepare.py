import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from torch_geometric.data import Data
import os

def main():
    print("⚙️ [FASE 1 - PREPARE] Memulai IndoBERT...")
    
    # 1. Baca data yang udah bersih
    try:
        df = pd.read_csv('data/processed/train_clean.csv')
        df = df.dropna()
    except Exception as e:
        print("⚠️ File train_clean.csv kaga ketemu! Jalanin clean.py dulu!")
        return

    print(f"📊 Banyak data yang mau diubah jadi Graph: {len(df)} baris.")

    # 2. Load model IndoBERT (Otomatis download dari HuggingFace)
    print("⏳ Mendownload/Memuat IndoBERT (indobenchmark/indobert-base-p1)...")
    print("Kalo baru pertama kali jalanin, ini butuh internet dan agak lama!")
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    tokenizer = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")
    model = AutoModel.from_pretrained("indobenchmark/indobert-base-p1")
    
    # Matikan mode training di IndoBERT biar RAM lu kaga meledak
    model.eval()

    graph_dataset = []
    
    print("🚀 Mulai ngubah teks jadi Matrix Graph... Sabar ini butuh waktu!")
    
    # 3. Looping setiap baris kalimat
    for idx, row in df.iterrows():
        teks = str(row['teks_bersih'])
        label = int(row['label'])
        
        # Konversi Label biar PyTorch kaga muntah
        if label == -1:
            label_tensor = torch.tensor([0], dtype=torch.long)
        elif label == 0:
            label_tensor = torch.tensor([1], dtype=torch.long)
        elif label == 1:
            label_tensor = torch.tensor([2], dtype=torch.long)
        else:
            continue
            
        # Kirim input token ke GPU
        inputs = tokenizer(teks, return_tensors="pt", truncation=True, max_length=64).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Ekstrak Fitur Node (Kata) dari IndoBERT
        node_features = outputs.last_hidden_state.squeeze(0).cpu()
        seq_length = node_features.size(0)
        
        # Bikin Relasi Graph (Garis antar kata yang bersebelahan)
        source_nodes = []
        target_nodes = []
        for i in range(seq_length - 1):
            source_nodes.extend([i, i+1])  # Kata A nempel sama Kata B
            target_nodes.extend([i+1, i])  # Kata B nempel sama Kata A (Dua arah)
            
        if seq_length > 1:
            edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)
        else:
            # Kalo cuma 1 kata, dia muter ke dirinya sendiri
            edge_index = torch.tensor([[0], [0]], dtype=torch.long)
            
        # 4. Bungkus jadi objek Graph PyTorch Geometric
        graph_data = Data(x=node_features, edge_index=edge_index, y=label_tensor)
        graph_dataset.append(graph_data)
        
        # Print progress biar lu kaga ngira laptop lu nge-hang
        if (idx + 1) % 500 == 0:
            print(f"⏳ Sudah memproses {idx + 1} kalimat...")
            
    # 5. Simpan semua graph-nya
    os.makedirs('data/processed', exist_ok=True)
    torch.save(graph_dataset, 'data/processed/graph_dataset.pt')
    
    print("✅ [FASE 1 - PREPARE] SUKSES!")
    print("Teks lu udah resmi jadi struktur Graph dan disimpen di 'data/processed/graph_dataset.pt'")

if __name__ == "__main__":
    main()