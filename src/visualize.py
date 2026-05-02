import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os

# Bikin folder buat nyimpen gambar hasil visualisasi
os.makedirs('reports/figures', exist_ok=True)

def buat_visualisasi():
    file_input = 'data/processed/hasil_prediksi_full.xlsx'
    
    if not os.path.exists(file_input):
        print(f"❌ File {file_input} kaga ada! Run predict.py dulu!")
        return

    # 1. Load Data
    df = pd.read_csv(file_input.replace('.xlsx', '.csv')) if not file_input.endswith('.xlsx') else pd.read_excel(file_input)
    
    print(f"📊 Menghitung statistik dari {len(df)} data...")

    # --- VISUALISASI 1: PIE CHART SENTIMEN ---
    plt.figure(figsize=(8, 8))
    counts = df['sentiment_prediction'].value_counts()
    colors = sns.color_palette('pastel')[0:len(counts)]
    
    plt.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=140, colors=colors, explode=[0.05]*len(counts))
    plt.title('Distribusi Sentimen Makan Bergizi Gratis (MBG)', fontsize=15)
    
    path_pie = 'reports/figures/sentiment_distribution.png'
    plt.savefig(path_pie)
    print(f"✅ Pie Chart berhasil disimpan di: {path_pie}")
    plt.close()

    # --- VISUALISASI 2: WORD CLOUD (Kata paling sering muncul) ---
    plt.figure(figsize=(12, 8))
    # Gabungin semua teks yang udah bersih jadi satu paragraf raksasa
    semua_teks = " ".join(df['text_cleaned'].astype(str))
    
    wordcloud = WordCloud(width=800, height=400, background_color='white', 
                          colormap='viridis', max_words=100).generate(semua_teks)
    
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Kata-kata Populer dalam Komentar Netizen', fontsize=15)
    
    path_wc = 'reports/figures/wordcloud_netizen.png'
    plt.savefig(path_wc)
    print(f"✅ WordCloud berhasil disimpan di: {path_wc}")
    plt.close()

    print("\n" + "="*50)
    print("🔥 VISUALISASI KELAR!")
    print("="*50)

if __name__ == "__main__":
    buat_visualisasi()