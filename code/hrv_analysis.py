from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import nolds
from scipy.interpolate import CubicSpline

matplotlib.use("Agg")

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
        rr_intervals = pd.read_csv(
            input_file,
            header=None,
            names=[Path(input_file).stem],
        ).squeeze()
    except FileNotFoundError:
        print(f"Не удалось прочитать файл:\t{input_file}")
        continue
    print(f"Прочитано интервалов:\t{rr_intervals.size}")

    rr_intervals_clean = rr_intervals[
        (rr_intervals >= 300) & (rr_intervals <= 2000)
    ]
    print(f"Удалено выбросов:\t{rr_intervals.size - rr_intervals_clean.size}")

    is_nn_interval_mask = np.concat(
        (
            np.ones(1, dtype=bool),
            np.zeros(rr_intervals_clean.size-1, dtype=bool),
        )
    )
    for interval_idx in range(1, rr_intervals_clean.size):
        current_interval = rr_intervals_clean.iloc[interval_idx]
        last_nn_interval = rr_intervals_clean.iloc[
            np.where(is_nn_interval_mask == True)[0].max()
        ]
        if abs(current_interval - last_nn_interval) / last_nn_interval < 0.2:
            is_nn_interval_mask[interval_idx] = True

    nn_intervals = rr_intervals_clean[is_nn_interval_mask]
    print(f"Удалено экстрасистол:\t{rr_intervals_clean.size - nn_intervals.size}")

    nn_intervals_mean = nn_intervals.mean()
    print(f"Среднее значение:\t{nn_intervals_mean:.2f}")

    nn_intervals_sdnn = nn_intervals.std()
    print(f"Среднеквадратическое отклонение SDNN:\t{nn_intervals_sdnn:.2f}")

    nn_intervals_cv = nn_intervals_sdnn / nn_intervals_mean * 100
    print(f"Коэффициент вариации:\t{nn_intervals_cv:.2f}%")

    nn_intervals_rmssd = ((nn_intervals.diff().dropna() ** 2).mean()) ** 0.5
    print(f"Среднеквадратическая разностная характеристика RMSSD:\t{nn_intervals_rmssd:.2f}")

    counts, bins = np.histogram(nn_intervals, bins=range(400, 1300, 50))
    plt.figure(figsize=(20, 8))
    plt.stairs(counts, bins)
    plt.savefig(f"../data_folder/processed_data/output/hrv_hist_{nn_intervals.name}.png")
    plt.close()

    nn_intervals_a_mo = (counts.max() / nn_intervals.size) * 100
    print(f"Амплитуда моды:\t{nn_intervals_a_mo:.4f}")

    nn_intervals_mo_bin_lidx = np.argmax(counts)
    nn_intervals_mo_bin_ridx = nn_intervals_mo_bin_lidx + 1
    nn_intervals_mo = (bins[nn_intervals_mo_bin_lidx] + bins[nn_intervals_mo_bin_ridx]) / 2
    print(f"Мода:\t{nn_intervals_mo}")

    first_nonzero_bin_lidx, last_nonzero_bin_lidx = np.flatnonzero(counts)[np.array([0,-1])]
    last_nonzero_bin_ridx = last_nonzero_bin_lidx + 1
    nn_intervals_mxdmn = bins[last_nonzero_bin_ridx] - bins[first_nonzero_bin_lidx]
    print(f"Вариационный размах:\t{nn_intervals_mxdmn:.2f}")

    nn_intervals_si = nn_intervals_a_mo / (2 * nn_intervals_mo * nn_intervals_mxdmn) * 1000000
    print(f"Индекс напряжения регуляторных систем:\t{nn_intervals_si:.2f}")

    fig, ax = plt.subplots(1, figsize=(60, 30))
    nn_intervals_mean_deviations = nn_intervals - nn_intervals.mean()
    autocorellation = np.correlate(nn_intervals_mean_deviations, nn_intervals_mean_deviations, mode="full")[nn_intervals_mean_deviations.size - 1 :] / np.sum(nn_intervals_mean_deviations**2)
    ax.stem(range(129), autocorellation[:129])
    plt.savefig(f"../data_folder/processed_data/output/hrv_autocorellation_{nn_intervals.name}.png")
    plt.close()
    print(f"Автокорреляция, сдвиг 1:\t{autocorellation[1]:.2f}")

    nn_intervals_slice = nn_intervals.iloc[:299]
    nn_intervals_slice_shifted = nn_intervals.iloc[1:300]

    plt.figure(figsize=(20, 8))
    plt.xlim(400, 1300)
    plt.ylim(400, 1300)
    plt.scatter(nn_intervals_slice, nn_intervals_slice_shifted)

    identity_line_x_coords = identity_line_y_coords = range(400, 1300, 1)
    
    plt.plot(identity_line_x_coords, identity_line_y_coords)

    ax = plt.gca()

    ellipse_center_coords = np.array([975, 975])

    ellipse = Ellipse(
        xy=ellipse_center_coords,
        width=300,
        height=110,
        edgecolor="r",
        fc="None",
        ls="solid",
        lw=3,
        angle=45
    )

    ax.add_patch(ellipse)
    plt.savefig(f"../data_folder/processed_data/output/hrv_scatter_{nn_intervals.name}.png")
    plt.close()

    timeline_sec = pd.concat([pd.Series([0.0]), nn_intervals[:-1].cumsum()]) / 1000

    plt.figure(figsize=(20, 8))
    plt.scatter(timeline_sec, nn_intervals)
    plt.plot(timeline_sec, nn_intervals)
    plt.title("Кардиоритмограмма")
    plt.savefig(f"../data_folder/processed_data/output/hrv_rhythmogram_{nn_intervals.name}.png")
    plt.close()

    timeline_sec_resampled = np.arange(0, timeline_sec.max(), 3)

    nn_intervals_interpolator = CubicSpline(timeline_sec, nn_intervals)
    nn_intervals_resampled = nn_intervals_interpolator(timeline_sec_resampled)

    plt.figure(figsize=(20, 8))
    plt.plot(timeline_sec_resampled, nn_intervals_resampled)
    plt.scatter(timeline_sec_resampled, nn_intervals_resampled)
    plt.title("Пульсограмма")
    plt.savefig(f"../data_folder/processed_data/output/hrv_pulsogram_{nn_intervals.name}.png")
    plt.close()

    nn_intervals_normalized = (nn_intervals - nn_intervals.mean()) / nn_intervals.max()
    nn_intervals_fft = np.fft.fft(nn_intervals_normalized)
    frequencies = np.fft.fftfreq(nn_intervals.shape[-1])

    frequencies_positive_mask = (frequencies >= 0)
    frequencies_positive = frequencies[frequencies_positive_mask]
    nn_intervals_fft_onesided = nn_intervals_fft[frequencies_positive_mask]

    power_spectrum = 2 * np.abs(np.power(nn_intervals_fft_onesided, 2))

    plt.figure(figsize=(20, 8))
    plt.plot(frequencies_positive, power_spectrum)
    plt.savefig(f"../data_folder/processed_data/output/hrv_spectrum_{nn_intervals.name}.png")
    plt.close()

    two_sided_power = np.abs(np.power(nn_intervals_fft, 2))

    high_frequency_power = 0
    low_frequency_power = 0
    very_low_frequency_power = 0
    ultra_low_frequency_power = 0

    for idx, frequency in enumerate(frequencies):
        if frequency >= 0.15 and frequency < 0.4:
            high_frequency_power += two_sided_power[idx]
        elif frequency >= 0.04 and frequency < 0.15:
            low_frequency_power += two_sided_power[idx]
        elif frequency >= 0.015 and frequency < 0.04:
            very_low_frequency_power += two_sided_power[idx]
        elif frequency >= 0 and frequency <= 0.015:
            ultra_low_frequency_power += two_sided_power[idx]

    total_power = high_frequency_power + low_frequency_power + very_low_frequency_power + ultra_low_frequency_power
    print(f"Общая мощность:\t{total_power:.2f}")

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

    names.append(nn_intervals.name)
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
