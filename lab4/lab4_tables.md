## Контроль поділу й калібрувальної вибірки

| Частина | Кількість | Сума імен | Збіг |
|---|---|---|---|
| train | 1200 | 11 993 084 | так |
| test | 1502 | 33 351 444 | так |

Калібрувальна вибірка: 200 зображень, сума імен 1 921 470; buildings 40, forest 35, glacier 36, mountain 33, sea 29, street 27. Збіг з контролем: так.

## 1. Експорт

| Величина | Значення |
|---|---|
| max abs різниця логітів ONNX − PyTorch | 1.72e-05 |
| Збіг класів (argmax) | 1,0000 |
| macro-F1 PyTorch | 0,9075 |
| macro-F1 ONNX FP32 | 0,9075 |
| Вузлів Conv / BatchNormalization | 20 / 0 |

Час: export 0,70 с; quant_pre_process 0,93 с; quantize_static_per_channel 6,00 с; quantize_static_per_tensor 5,73 с

## 3. Якість (test, n = 1502)

| Варіант | macro-F1 | accuracy | Згода з FP32 | b | c | Δacc ± SE | Вердикт |
|---|---|---|---|---|---|---|---|
| FP32 | 0,9075 | 0,9055 | 1 | 0 | 0 | – | – |
| INT8 (per-channel) | 0,9063 | 0,9041 | 0,9933 | 3 | 5 | -0,0013 ± 0,0019 | не відрізняється від шуму |
| INT8 per-tensor (дослід) | 0,9023 | 0,9001 | 0,9840 | 7 | 15 | -0,0053 ± 0,0031 | не відрізняється від шуму |

SE однієї моделі √(p(1−p)/n) = 0,0075; парна SE = 0,0019; відношення 4,01.

## 4. Діапазони каналів

| Згортка | Форма | r = max αc / median αc | log2 r, біт |
|---|---|---|---|
| `/conv1/Conv` | 64×3×7×7 | 6,67 | 2,74 |
| `/layer3/layer3.1/conv2/Conv` | 256×256×3×3 | 5,90 | 2,56 |
| `/layer4/layer4.1/conv1/Conv` | 512×512×3×3 | 4,98 | 2,32 |

Медіана r за 20 згортками: 3,77 (1,91 біта).

<details><summary>Усі згортки</summary>

| Згортка | r | log2 r |
|---|---|---|
| `/conv1/Conv` | 6,67 | 2,74 |
| `/layer1/layer1.0/conv1/Conv` | 2,03 | 1,02 |
| `/layer1/layer1.0/conv2/Conv` | 2,92 | 1,55 |
| `/layer1/layer1.1/conv1/Conv` | 2,17 | 1,12 |
| `/layer1/layer1.1/conv2/Conv` | 3,01 | 1,59 |
| `/layer2/layer2.0/conv1/Conv` | 2,57 | 1,36 |
| `/layer2/layer2.0/conv2/Conv` | 3,02 | 1,60 |
| `/layer2/layer2.0/downsample/downsample.0/Conv` | 4,40 | 2,14 |
| `/layer2/layer2.1/conv1/Conv` | 2,24 | 1,17 |
| `/layer2/layer2.1/conv2/Conv` | 4,08 | 2,03 |
| `/layer3/layer3.0/conv1/Conv` | 2,42 | 1,28 |
| `/layer3/layer3.0/conv2/Conv` | 3,76 | 1,91 |
| `/layer3/layer3.0/downsample/downsample.0/Conv` | 4,92 | 2,30 |
| `/layer3/layer3.1/conv1/Conv` | 3,03 | 1,60 |
| `/layer3/layer3.1/conv2/Conv` | 5,90 | 2,56 |
| `/layer4/layer4.0/conv1/Conv` | 3,78 | 1,92 |
| `/layer4/layer4.0/conv2/Conv` | 4,30 | 2,10 |
| `/layer4/layer4.0/downsample/downsample.0/Conv` | 4,52 | 2,18 |
| `/layer4/layer4.1/conv1/Conv` | 4,98 | 2,32 |
| `/layer4/layer4.1/conv2/Conv` | 4,04 | 2,01 |

</details>

## 5. Затримка (B = 1, 1 потік, 3 × (20 прогрівів + 100 вимірів))

| Варіант | Файл, МБ | p50, мс | p95, мс | p50 за раундами, мс |
|---|---|---|---|---|
| FP32 | 44,71 | 48,00 | 72,46 | 45,17 / 46,47 / 51,86 |
| INT8 | 11,30 | 17,61 | 34,34 | 17,57 / 16,60 / 18,54 |

Розмір менший у 3,96 раза; прискорення p50 ×2,73, p95 ×2,11. Відрізки p50 за раундами: FP32 [45,17; 51,86], INT8 [16,60; 18,54] — не перетинаються: зміна затримки виміряна.

## Середовище

CPU: 12th Gen Intel(R) Core(TM) i5-12450H; ОС: Windows-11-10.0.26100-SP0; Python 3.12.5, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, ONNX 1.23.2, ONNX Runtime 1.32.0; intra/inter потоків 1/1; пакет 1.
