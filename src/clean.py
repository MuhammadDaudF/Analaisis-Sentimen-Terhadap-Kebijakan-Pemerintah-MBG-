import pandas as pd
import re
import string
import os

def bersihin_teks(text):
    if not isinstance(text, str):
        return ""
    # 1. Huruf kecil semua
    text = text.lower()
    # 2. Hapus URL/Link
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # 3. Hapus mention (@) dan hashtag (#)
    text = re.sub(r'\@\w+|\#', '', text)
    # 4. Hapus tanda baca
    text = text.translate(str.maketrans('', '', string.punctuation))
    # 5. Hapus angka 
    text = re.sub(r'\d+', '', text)
    # 6. Hapus spasi dobel 
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    print("🧹 [FASE 1] Mulai nyapu dataset utama (dataset_bersih_dan_asal.csv)...")
    os.makedirs('data/processed', exist_ok=True)
    
    try:
        # BACA DATASET TRAINING LU
        df = pd.read_csv('data/raw/dataset_bersih_dan_asal.csv')
        
        # Buang baris cacat yang kaga ada teks atau labelnya
        df = df.dropna(subset=['teks', 'label'])
        
        # Pastiin labelnya angka (-1, 0, 1)
        df['label'] = df['label'].astype(int)
        
        # Bersihin teksnya
        df['teks_bersih'] = df['teks'].apply(bersihin_teks)
        
        # Buang yang abis dibersihin malah jadi kosong
        df = df[df['teks_bersih'] != ""]
        
        # Simpen khusus kolom yang kepake aja buat di-train
        df_final = df[['teks_bersih', 'label']]
        df_final.to_csv('data/processed/train_clean.csv', index=False)
        
        print("✅ [FASE 1] Data Training BERHASIL dibersihin!")
        print(f"📊 Total baris siap diubah jadi Graph: {len(df_final)} baris.")
        print("\nDistribusi Label Model Lu:")
        print(df_final['label'].value_counts())
        
    except Exception as e:
        print(f"⚠️ [FASE 1] ERROR: {e}")

if __name__ == "__main__":
    main()