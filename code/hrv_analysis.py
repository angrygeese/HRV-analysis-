import pandas as pd
import numpy as np
import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline
import nolds

input_files = [
    "../data_folder/raw_data/subject_01.csv",
    "../data_folder/raw_data/subject_02.csv",
    "../data_folder/raw_data/subject_03.csv",
    "../data_folder/raw_data/subject_04.csv",
]

names = []
means = []
sdnns = []
rmssds = []
stress = []
lfhf = []
hurst = []
states = []

for input_file in input_files:
    print("=====", input_file, "=====")
    try:
        rr_intervals = pd.read_csv(input_file, header=None)[0]
    except:
        print(f"Не удалось прочитать файл:\t{input_file}")
        continue
    print(f"Прочитано интервалов:\t{rr_intervals.size}")

    rr_intervals_clean = []
    for rr_interval in rr_intervals:
        if rr_interval >= 300 and rr_interval <= 2000:
            rr_intervals_clean.append(rr_interval)
    print(f"Удалено выбросов:\t{rr_intervals.size - len(rr_intervals_clean)}")

    nn_intervals = [rr_intervals_clean[0]]
    for interval_idx in range(1, len(rr_intervals_clean)):
        current_interval = rr_intervals_clean[interval_idx]
        last_nn_interval = nn_intervals[-1]
        if abs(current_interval - last_nn_interval) / last_nn_interval < 0.2:
            nn_intervals.append(current_interval)
    print(f"Удалено экстрасистол:\t{len(rr_intervals_clean) - len(nn_intervals)}")

    nn_intervals = pd.DataFrame(nn_intervals)

    nn_intervals_mean = nn_intervals[0].mean()
    print(f"Среднее значение:\t{nn_intervals_mean:.2f}")

    nn_intervals_sdnn = 0
    for i in nn_intervals[0]:
        nn_intervals_sdnn += math.pow(i - nn_intervals_mean, 2)

    nn_intervals_sdnn = math.sqrt(nn_intervals_sdnn / (nn_intervals[0].size - 1))
    print(f"Среднеквадратическое отклонение SDNN:\t{nn_intervals_sdnn:.2f}")

    nn_intervals_cv = nn_intervals_sdnn / nn_intervals_mean * 100
    print(f"Коэффициент вариации:\t{nn_intervals_cv:.2f}%")

    nn_intervals_rmssd = 0
    for i in range(nn_intervals[0].size - 1):
        nn_intervals_rmssd += math.pow(nn_intervals[0][i] - nn_intervals[0][i + 1], 2)

    nn_intervals_rmssd = math.sqrt(nn_intervals_rmssd / (nn_intervals[0].size - 1))
    print(f"Среднеквадратическая разностная характеристика RMSSD:\t{nn_intervals_rmssd:.2f}")

    plt.figure(figsize=(20, 8))
    counts = plt.hist(nn_intervals[0], bins=range(400, 1300, 50))
    plt.savefig(f"../data_folder/processed_data/output/hrv_hist_{input_file[-14:-4]}.png")
    plt.close()

    nn_intervals_a_mo = max(counts[0]) / nn_intervals[0].size * 100
    print(f"Амплитуда моды:\t{nn_intervals_a_mo:.4f}")

    nn_intervals_mo = (950 + 1000) / 2.0
    print(f"Мода:\t{nn_intervals_mo}")

    nn_intervals_mxdmn = 0

    for interval in counts[0]:
        if interval != 0:
            nn_intervals_mxdmn += 50

    print(f"Вариационный размах:\t{nn_intervals_mxdmn:.2f}")

    nn_intervals_si = nn_intervals_a_mo / (2 * nn_intervals_mo * nn_intervals_mxdmn) * 1000000
    print(f"Индекс напряжения регуляторных систем:\t{nn_intervals_si:.2f}")

    fig, ax = plt.subplots(1, figsize=(60, 30))
    nn_intervals_mean_deviations = nn_intervals[0] - nn_intervals[0].mean()
    autocorellation = np.correlate(nn_intervals_mean_deviations, nn_intervals_mean_deviations, mode="full")[nn_intervals_mean_deviations.size - 1 :] / np.sum(nn_intervals_mean_deviations**2)
    ax.stem(range(129), autocorellation[:129])
    plt.savefig(f"../data_folder/processed_data/output/hrv_autocorellation_{input_file[-14:-4]}.png")
    plt.close()
    print(f"Автокорреляция, сдвиг 1:\t{autocorellation[1]:.2f}")

    nn_intervals_slice = nn_intervals.iloc[:299]
    nn_intervals_slice_shifted = nn_intervals.iloc[1:300]

    plt.figure(figsize=(20, 8))
    plt.xlim(400, 1300)
    plt.ylim(400, 1300)
    plt.scatter(nn_intervals_slice, nn_intervals_slice_shifted)

    identity_line_x_coords = range(400, 1300, 1)
    identity_line_y_coords = range(400, 1300, 1)
    plt.plot(identity_line_x_coords, identity_line_y_coords)

    ax = plt.gca()

    ellipse_center_coords = np.array([975, 975])

    ellipse = Ellipse(
        xy=ellipse_center_coords, width=300, height=110, edgecolor="r", fc="None", ls="solid", lw=3, angle=45
    )

    ax.add_patch(ellipse)
    plt.savefig(f"../data_folder/processed_data/output/hrv_scatter_{input_file[-14:-4]}.png")
    plt.close()

    y = nn_intervals[0]

    total_time_us = []
    current_timestamp = 0

    for nn_interval in y:
        total_time_us.append(current_timestamp / 1000)
        current_timestamp += nn_interval

    plt.figure(figsize=(20, 8))
    plt.scatter(total_time_us, y)
    plt.plot(total_time_us, y)
    plt.title("Кардиоритмограмма")
    plt.savefig(f"../data_folder/processed_data/output/hrv_rhythmogram_{input_file[-14:-4]}.png")
    plt.close()

    total_time_us_resampled = np.arange(0, total_time_us[len(total_time_us) - 1], 3)

    nn_intervals_interpolator = CubicSpline(total_time_us, y)
    nn_intervals_resampled = nn_intervals_interpolator(total_time_us_resampled)

    plt.figure(figsize=(20, 8))
    plt.plot(total_time_us_resampled, nn_intervals_resampled)
    plt.scatter(total_time_us_resampled, nn_intervals_resampled)
    plt.title("Пульсограмма")
    plt.savefig(f"../data_folder/processed_data/output/hrv_pulsogram_{input_file[-14:-4]}.png")
    plt.close()

    nn_intervals_fft = np.fft.fft((y - y.mean()) / y.max())
    frequencies = np.fft.fftfreq(y.shape[-1])

    frequencies_positive = frequencies[0 : len(frequencies) // 2]
    nn_intervals_fft_positive = nn_intervals_fft[0 : len(nn_intervals_fft) // 2]

    power_spectrum = 2 * np.abs(np.power(nn_intervals_fft_positive, 2))

    plt.figure(figsize=(20, 8))
    plt.plot(frequencies_positive, power_spectrum)
    plt.savefig(f"../data_folder/processed_data/output/hrv_spectrum_{input_file[-14:-4]}.png")
    plt.close()

    two_sided_power = np.abs(np.power(nn_intervals_fft, 2))

    high_frequency_power = 0
    for i in range(0, len(frequencies)):
        if frequencies[i] >= 0.15 and frequencies[i] < 0.4:
            high_frequency_power += two_sided_power[i]

    low_frequency_power = 0
    for i in range(0, len(frequencies)):
        if frequencies[i] >= 0.04 and frequencies[i] < 0.15:
            low_frequency_power += two_sided_power[i]

    very_low_frequency_power = 0
    for i in range(0, len(frequencies)):
        if frequencies[i] >= 0.015 and frequencies[i] < 0.04:
            very_low_frequency_power += two_sided_power[i]

    ultra_low_frequency_power = 0
    for i in range(0, len(frequencies)):
        if frequencies[i] >= 0 and frequencies[i] <= 0.015:
            ultra_low_frequency_power += two_sided_power[i]

    total_power = high_frequency_power + low_frequency_power + very_low_frequency_power + ultra_low_frequency_power
    print(np.round(total_power, 2))

    print(f"Высокочастотный диапазон:\t{(high_frequency_power / total_power):.2f}")
    print(f"Низкочастотный диапазон:\t{(low_frequency_power / total_power):.2f}")
    print(f"Очень низкочастотный диапазон:\t{(very_low_frequency_power / total_power):.2f}")
    print(f"Ультра низкочастотный компонент:\t{(ultra_low_frequency_power / total_power):.2f}")

    print(f"Индекс централизации:\t{((very_low_frequency_power + low_frequency_power) / high_frequency_power):.2f}")
    print(f"Индекс вагосимпатического взаимодействия:\t{(low_frequency_power / high_frequency_power):.2f}")
    print(f"Индекс активации подкорковых нервных центров:\t{(low_frequency_power / very_low_frequency_power):.2f}")

    hurst_index = nolds.hurst_rs(nn_intervals)
    print(f"Индекс Херста:\t{hurst_index:.1f}")

    fluctuation = nolds.dfa(nn_intervals)

    print(f"Показатель флуктуации a:\t{fluctuation:.1f}")

    if nn_intervals_sdnn < 70:
        state = "сниженная вариабельность"
    elif nn_intervals_sdnn < 100:
        state = "нормальная вариабельность"
    else:
        state = "повышенная вариабельность"

    if nn_intervals_si > 35:
        state += ", напряжение"
    elif nn_intervals_si < 30:
        state += ", расслабление"
    print(f"Состояние:\t{state}")

    names.append(input_file[-14:-4])
    means.append(np.round(nn_intervals_mean, 2))
    sdnns.append(np.round(nn_intervals_sdnn, 2))
    rmssds.append(np.round(nn_intervals_rmssd, 2))
    stress.append(np.round(nn_intervals_si, 2))
    lfhf.append(np.round(low_frequency_power / high_frequency_power, 2))
    hurst.append(np.round(hurst_index, 2))
    states.append(state)

summary = pd.DataFrame(
    {
        "subject": names,
        "mean": means,
        "sdnn": sdnns,
        "rmssd": rmssds,
        "stress_index": stress,
        "lf_hf": lfhf,
        "hurst": hurst,
        "state": states,
    }
)
summary.to_csv("../data_folder/processed_data/output/hrv_summary.csv", index=False)
print("=====  Сводка  =====")
print(summary.to_string())
