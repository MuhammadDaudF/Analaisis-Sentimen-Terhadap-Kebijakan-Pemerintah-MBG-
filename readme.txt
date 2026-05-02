Judul : Integrasi IndoBERT dan Graph Convolutional Network untuk Analisis Sentimen 
        Berbasis Aspek pada Kebijakan Publik Indonesia dalam Framework MLOps

Pada Tahap Crawling menggunakan platform YouTube, jika dibandingkan dengan Twitter atau X, pembaruan data memang kalah cepat per detiknya. 
Hal ini dikarenakan YouTube memerlukan adanya video terkait suatu topik terlebih dahulu sebelum komputasi crawling terhadap komentarnya bisa dilakukan.

Pada Tahap Cleaning kata/kalimat slang, di sini saya menggunakan data leksikon yang sudah dikumpulkan oleh peneliti NLP melalui repositori open-source publik di GitHub 
(Colloquial Indonesian Lexicon), yang kemudian digabungkan dengan kamus kustom spesifik domain serta implementasi filter batasan jumlah kata secara dinamis. Hal ini dilakukan agar memudahkan saya dalam menerjemahkan kata/kalimat slang, 
sekaligus membuang noise berupa spam emoticon atau komentar yang tidak memenuhi standar panjang kalimat.

Kemudian pada tahap Labeling, di sini saya menerapkan skenario eksperimen A/B Testing menggunakan tiga variasi pre-trained model bahasa Indonesia dari HuggingFace Transformers, 
yaitu w11wo/indonesian-roberta-base-sentiment-classifier, mdhugol/indonesia-bert-sentiment-classification, dan indobenchmark/indobert-base-p1 (sebagai baseline). 
Pendekatan komparatif ini digunakan untuk mencari model terbaik dalam melakukan identifikasi sentimen, apakah suatu komentar masuk ke dalam kategori Positif, Negatif, atau Netral, 
sehingga tingkat akurasi pemetaan opini publik tersebut menjadi lebih valid.