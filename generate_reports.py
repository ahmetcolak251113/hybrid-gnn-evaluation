import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import argparse
import os

def main():
    # Komut satırı argümanlarını ayarlama
    parser = argparse.ArgumentParser(description="JSON sonuç dosyasından model performans raporları üretir.")
    parser.add_argument("--results-file", type=str, required=True, help="Okunacak JSON sonuç dosyasının yolu (örn: outputs/comparison_texas.json)")
    args = parser.parse_args()

    # 1. Veri Tanımlaması (Dinamik Okuma)
    if not os.path.exists(args.results_file):
        print(f"Hata: Belirtilen dosya bulunamadı: {args.results_file}")
        return

    with open(args.results_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not data:
        print("Uyarı: JSON dosyası boş. Rapor oluşturulamadı.")
        return

    df = pd.DataFrame(data)

    base_name = os.path.splitext(os.path.basename(args.results_file))[0]
    output_dir = os.path.dirname(args.results_file) or "."

    excel_filename = os.path.join(output_dir, f"{base_name}_results.xlsx")
    df.to_excel(excel_filename, index=False, engine='openpyxl')
    print(f"[BİLGİ] Veriler başarıyla {excel_filename} dosyasına aktarıldı.")

    sns.set_theme(style="whitegrid")

    g_acc = sns.catplot(
        data=df, kind="bar",
        x="feature_set", y="accuracy", hue="classifier", col="encoder",
        palette="muted", alpha=.8, height=5, aspect=1.2
    )
    g_acc.despine(left=True)
    g_acc.set_axis_labels("Özellik Seti (Feature Set)", "Doğruluk (Accuracy)")
    g_acc.legend.set_title("Sınıflandırıcı")
    g_acc.figure.suptitle("Encoder ve Özellik Setlerine Göre Doğruluk (Accuracy) Karşılaştırması", y=1.05)

    for ax in g_acc.axes.flat:
        for container in ax.containers:
            ax.bar_label(container, fmt='%.3f', padding=3, size=9)

    acc_img_filename = os.path.join(output_dir, f"{base_name}_accuracy.png")
    g_acc.savefig(acc_img_filename, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[BİLGİ] Accuracy grafiği başarıyla {acc_img_filename} dosyasına kaydedildi.")

    g_f1 = sns.catplot(
        data=df, kind="bar",
        x="feature_set", y="f1_macro", hue="classifier", col="encoder",
        palette="viridis", alpha=.8, height=5, aspect=1.2
    )
    g_f1.despine(left=True)
    g_f1.set_axis_labels("Özellik Seti (Feature Set)", "F1-Macro Skoru")
    g_f1.legend.set_title("Sınıflandırıcı")
    g_f1.figure.suptitle("Encoder ve Özellik Setlerine Göre F1-Macro Karşılaştırması", y=1.05)

    for ax in g_f1.axes.flat:
        for container in ax.containers:
            ax.bar_label(container, fmt='%.3f', padding=3, size=9)

    f1_img_filename = os.path.join(output_dir, f"{base_name}_f1_macro.png")
    g_f1.savefig(f1_img_filename, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[BİLGİ] F1-Macro grafiği başarıyla {f1_img_filename} dosyasına kaydedildi.")

if __name__ == "__main__":
    main()