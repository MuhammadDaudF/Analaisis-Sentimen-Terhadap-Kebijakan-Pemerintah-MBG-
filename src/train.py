import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
import os

# BANGUN STRUKTUR OTAK (ARSITEKTUR GCN)
class GCN_Sentiment(torch.nn.Module):
    def __init__(self, hidden_channels):
        super(GCN_Sentiment, self).__init__()
        self.conv1 = GCNConv(768, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.lin = torch.nn.Linear(hidden_channels, 3)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = self.conv2(x, edge_index)
        x = x.relu()
        x = global_mean_pool(x, batch)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.lin(x)
        return x

if __name__ == "__main__":
    import yaml
    from sklearn.model_selection import train_test_split
    from torch_geometric.loader import DataLoader

    # 1. BACA REMOT KONTROL (params.yaml)
    print("📡 Menyambungkan ke params.yaml...")
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)['train']

    # Masukin ke variabel biar gampang dipanggil
    EPOCHS = params['epochs']
    LR = params['learning_rate']
    BATCH_SIZE = params['batch_size']
    HIDDEN_CH = params['hidden_channels']

    # 2. BUKA MATA MESIN (LOAD DATA)
    print("⏳ Sedang memuat dataset Graph...")
    # Inget penyakit PyTorch 2.6 kemaren! weights_only=False tetep dipasang!
    dataset = torch.load('data/processed/graph_dataset.pt', weights_only=False)

    # 3. PEMBAGIAN DATA 80-20
    print("✂️ Membelah data jadi 80% Latihan (Train) dan 20% Ujian (Test)...")
    train_dataset, test_dataset = train_test_split(dataset, test_size=0.2, random_state=42)

    # DataLoader PAKE PARAMETER DARI YAML
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Pasang Arsitektur PAKE PARAMETER DARI YAML
    model = GCN_Sentiment(hidden_channels=HIDDEN_CH)
    # Optimizer PAKE PARAMETER DARI YAML
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = torch.nn.CrossEntropyLoss()

    # 4. FUNGSI BELAJAR (TRAINING)
    def train():
        model.train()
        total_loss = 0
        for data in train_loader:
            optimizer.zero_grad()
            y = data.y.clone()
            if y.min() < 0:
                y = y + 1 
                
            out = model(data.x, data.edge_index, data.batch)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(train_loader)

    # 5. FUNGSI UJIAN (TESTING)
    def test(loader):
        model.eval()
        correct = 0
        for data in loader:
            y = data.y.clone()        # ✅ ambil dari data
            out = model(data.x, data.edge_index, data.batch)
            pred = out.argmax(dim=1)
            correct += int((pred == y).sum())
        return correct / len(loader.dataset)

    # 6. MULAI SEKOLAHIN MESIN (EPOCH DARI YAML)
    print(f"\n🚀 MULAI TRAINING GCN ({EPOCHS} Putaran | LR: {LR})...")
    for epoch in range(1, EPOCHS + 1):
        loss = train()
        train_acc = test(train_loader)
        test_acc = test(test_loader)
        print(f'Putaran ke-{epoch:02d} | Loss: {loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}')

    # 7. SAVE HASIL OTAK
    print("\n💾 Sedang menyimpan otak mesin ke dalam file...")
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/model_gcn_terbaik.pt')
    print("✅ PROGRES TRAIN SELESAI!")