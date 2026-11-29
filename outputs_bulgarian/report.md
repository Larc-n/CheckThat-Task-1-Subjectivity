# LAPORAN | stage=final | data=dfc38557a8cf
waktu UTC: 2026-11-29 02:14
python=3.13.16 torch=2.11.0+cu130 transformers=5.20.2 sklearn=1.6.1 device=cuda

## Data
train: kalimat didekode dari kutip CSV=0
train mentah: n=729 OBJ=406 SUBJ=323 sha256=9aa3b8884214ed66
train: kalimat diawali kutip ASCII=39 berisi kutip ganda berurutan=0
dev: kalimat didekode dari kutip CSV=0
dev mentah: n=314 OBJ=175 SUBJ=139 sha256=d56cb3dfa4913144
dev: kalimat diawali kutip ASCII=9 berisi kutip ganda berurutan=0
devtest: kalimat didekode dari kutip CSV=45
devtest mentah: n=250 OBJ=143 SUBJ=107 sha256=fbfae10b75af4a12
devtest: kalimat diawali kutip ASCII=14 berisi kutip ganda berurutan=0
train dibuang: konflik=0 duplikat=0 bocor_ke_eval=0; sisa=729 OBJ=406 SUBJ=323
tumpang tindih dev & dev-test (hanya dilaporkan): 0
class weight OBJ=0.8978 SUBJ=1.1285

## Cek model
(belum ada)

## Baseline
baseline.py resmi

## Scorer resmi (B0, dev)
rc=0
INFO : The file is properly formatted
INFO : Started evaluating results for Task 1...
INFO : 
            macro-F1: 0.7517
            macro-P: 0.7515
            macro-R: 0.7519
            
            SUBJ-F1: 0.7240
            SUBJ-P: 0.7214
            SUBJ-R: 0.7266
            
            accuracy: 0.7548
        

Hitungan notebook untuk file yang sama: macro_f1=0.7517

## Pemilihan enkoder (dev)
ENC=K4
K2 usmiva/bert-web-bg-cased lr=1e-05 mean=0.7572 std=0.0084 pilot={'1e-05': 0.7604, '2e-05': 0.756, '3e-05': 0.7404}
K3 xlm-roberta-base lr=1e-05 mean=0.7911 std=0.0208 pilot={'1e-05': 0.7935, '2e-05': 0.7921, '3e-05': 0.7928}
K4 microsoft/mdeberta-v3-base lr=2e-05 mean=0.8273 std=0.0080 pilot={'1e-05': 0.8153, '2e-05': 0.8255, '3e-05': 0.8031}

## M-Final (dipilih di dev)
{"M_Final": "M-W (thr)", "dev_f1": 0.8302082683286939, "best_dev_f1": 0.8323541976243891}

## Run
jumlah=46 total_menit=116.1
run satu kelas: tidak ada
M-F seed=13 dev_f1=0.8100 epoch=6
M-F seed=21 dev_f1=0.8139 epoch=8
M-F seed=42 dev_f1=0.8252 epoch=7
M-F seed=87 dev_f1=0.8257 epoch=7
M-F seed=100 dev_f1=0.8197 epoch=10
M-W seed=13 dev_f1=0.8232 epoch=10
M-W seed=21 dev_f1=0.8204 epoch=6
M-W seed=42 dev_f1=0.8255 epoch=7
M-W seed=87 dev_f1=0.8410 epoch=10
M-W seed=100 dev_f1=0.8266 epoch=7
M-WS seed=13 dev_f1=0.8150 epoch=10
M-WS seed=21 dev_f1=0.8324 epoch=7
M-WS seed=42 dev_f1=0.8418 epoch=7
M-WS seed=87 dev_f1=0.8127 epoch=10
M-WS seed=100 dev_f1=0.8226 epoch=6
M-WS-acak seed=13 dev_f1=0.8062 epoch=9
M-WS-acak seed=21 dev_f1=0.8184 epoch=8
M-WS-acak seed=42 dev_f1=0.8055 epoch=5
M-WS-acak seed=87 dev_f1=0.8022 epoch=7
M-WS-acak seed=100 dev_f1=0.8086 epoch=7
X2-gated seed=13 dev_f1=0.8205 epoch=8
X2-gated seed=21 dev_f1=0.8353 epoch=6
X2-gated seed=42 dev_f1=0.8201 epoch=10
X2-gated seed=87 dev_f1=0.8236 epoch=8
X2-gated seed=100 dev_f1=0.8335 epoch=10
X5-smooth seed=13 dev_f1=0.8174 epoch=9
X5-smooth seed=21 dev_f1=0.8218 epoch=8
X5-smooth seed=42 dev_f1=0.8198 epoch=7
X5-smooth seed=87 dev_f1=0.8322 epoch=6
X5-smooth seed=100 dev_f1=0.8482 epoch=9

## Metrik dev
        kondisi  macro_f1  macro_p  macro_r  subj_p  subj_r  subj_f1  obj_f1    std
             B0    0.7517   0.7515   0.7519  0.7214  0.7266   0.7240  0.7794 0.0000
            M-W    0.8273   0.8292   0.8272  0.8129  0.8029   0.8068  0.8478 0.0080
      M-W (thr)    0.8302   0.8319   0.8308  0.8099  0.8158   0.8115  0.8489 0.0073
           M-WS    0.8249   0.8273   0.8240  0.8174  0.7885   0.8020  0.8478 0.0122
     M-WS (thr)    0.8294   0.8304   0.8295  0.8116  0.8086   0.8095  0.8493 0.0126
            M-F    0.8189   0.8219   0.8176  0.8144  0.7770   0.7946  0.8433 0.0069
      M-F (thr)    0.8299   0.8318   0.8299  0.8146  0.8072   0.8097  0.8501 0.0065
      M-WS-acak    0.8082   0.8168   0.8085  0.8026  0.7770   0.7844  0.8319 0.0062
M-WS-acak (thr)    0.8155   0.8197   0.8158  0.8010  0.7928   0.7943  0.8368 0.0127
       X2-gated    0.8266   0.8317   0.8242  0.8360  0.7683   0.8004  0.8527 0.0073
 X2-gated (thr)    0.8297   0.8332   0.8281  0.8300  0.7842   0.8060  0.8535 0.0072
      X5-smooth    0.8279   0.8291   0.8273  0.8153  0.7986   0.8065  0.8492 0.0127
X5-smooth (thr)    0.8324   0.8339   0.8317  0.8212  0.8029   0.8115  0.8532 0.0118

## Bootstrap dev
              RQ          A         B   delta  ci_low  ci_high      p
             RQ1        M-W        B0  0.0756  0.0314   0.1213 0.0006
             RQ2       M-WS       M-W -0.0024 -0.0149   0.0096 0.6939
     RQ2 kontrol       M-WS M-WS-acak  0.0167  0.0039   0.0300 0.0138
             RQ3        M-F       M-W -0.0084 -0.0211   0.0040 0.1892
RQ4 X2 vs concat   X2-gated      M-WS  0.0017 -0.0116   0.0153 0.7983
          RQ4 X5  X5-smooth       M-W  0.0005 -0.0105   0.0115 0.9293
             RQ4  M-W (thr)        B0  0.0785  0.0340   0.1246 0.0004
      RQ4 vs M-W  M-W (thr)       M-W  0.0029 -0.0019   0.0081 0.2528
    sekunder thr  M-W (thr)       M-W  0.0029 -0.0019   0.0081 0.2528
    sekunder thr M-WS (thr)      M-WS  0.0045 -0.0020   0.0117 0.1834
    sekunder thr  M-F (thr)       M-F  0.0110  0.0020   0.0204 0.0160

## Metrik devtest
        kondisi  macro_f1  macro_p  macro_r  subj_p  subj_r  subj_f1  obj_f1    std
             B0    0.7450   0.7441   0.7480  0.6897  0.7477   0.7175  0.7726 0.0000
            M-W    0.7719   0.7749   0.7712  0.7493  0.7271   0.7366  0.8071 0.0207
      M-W (thr)    0.7708   0.7738   0.7710  0.7431  0.7364   0.7377  0.8039 0.0218
           M-WS    0.7709   0.7721   0.7710  0.7401  0.7364   0.7374  0.8044 0.0171
     M-WS (thr)    0.7754   0.7762   0.7773  0.7335  0.7645   0.7474  0.8034 0.0136
            M-F    0.7652   0.7693   0.7638  0.7488  0.7065   0.7259  0.8045 0.0097
      M-F (thr)    0.7722   0.7753   0.7736  0.7379  0.7514   0.7421  0.8023 0.0161
      M-WS-acak    0.7645   0.7700   0.7650  0.7401  0.7271   0.7299  0.7990 0.0214
M-WS-acak (thr)    0.7712   0.7735   0.7720  0.7393  0.7439   0.7398  0.8027 0.0247
       X2-gated    0.7711   0.7779   0.7682  0.7699  0.6916   0.7282  0.8140 0.0065
 X2-gated (thr)    0.7713   0.7760   0.7694  0.7602  0.7065   0.7316  0.8111 0.0064
      X5-smooth    0.7619   0.7642   0.7622  0.7315  0.7271   0.7277  0.7962 0.0350
X5-smooth (thr)    0.7634   0.7661   0.7638  0.7335  0.7290   0.7294  0.7975 0.0296

## Bootstrap devtest
              RQ          A         B   delta  ci_low  ci_high      p
             RQ1        M-W        B0  0.0269 -0.0217   0.0759 0.2880
             RQ2       M-WS       M-W -0.0010 -0.0183   0.0161 0.9311
     RQ2 kontrol       M-WS M-WS-acak  0.0065 -0.0094   0.0225 0.4250
             RQ3        M-F       M-W -0.0067 -0.0222   0.0085 0.3964
RQ4 X2 vs concat   X2-gated      M-WS  0.0001 -0.0191   0.0187 0.9895
          RQ4 X5  X5-smooth       M-W -0.0099 -0.0226   0.0028 0.1252
             RQ4  M-W (thr)        B0  0.0258 -0.0221   0.0743 0.3016
      RQ4 vs M-W  M-W (thr)       M-W -0.0011 -0.0066   0.0044 0.6945
    sekunder thr  M-W (thr)       M-W -0.0011 -0.0066   0.0044 0.6945
    sekunder thr M-WS (thr)      M-WS  0.0045 -0.0045   0.0136 0.3268
    sekunder thr  M-F (thr)       M-F  0.0070 -0.0064   0.0204 0.2896

Catatan: skor dev optimistis (dipakai early stopping, pemilihan, dan threshold).

## Kata paling berpengaruh (dev, M-W)
ke SUBJ: всяка(0.484), май(0.353), явно(0.313), древните(0.249), никой(0.229), акциите(0.220), сега(0.195), някои(0.189), роди(0.181), такъв(0.168), точно(0.161), ладен(0.149), кой(0.146), среда(0.141), тръмп(0.129)
ke OBJ: казваше(-0.910), операцията(-0.483), бани(-0.479), ограничим(-0.459), крие(-0.458), във(-0.431), протоколите(-0.325), селото(-0.317), c(-0.297), мисията(-0.295), намира(-0.290), според(-0.285), държави(-0.275), идеята(-0.260), пример(-0.244)

## Kesalahan
dev: asli OBJ salah di mayoritas seed M-W = 25
  - [227e1db4-8d92-44d1-bb63-da60046b0d81] Хилядите роби, построили светилището на божеството, били избити до крак, за да не разнесат свещената тайна.
  - [d1e4a902-e941-4097-bd3d-c61eaf7d9444] Сега, гражданската базилика която разкрихме – това е единствената гражданска базилика на територията на Балканския полуостров, та в нейната среда минаваше незаконен път.
  - [fdf247bd-93ef-45df-935d-c5efedf83628] Акциите и облигациите поскъпнаха – акциите заради реалния растеж, а облигациите заради понижаването на лихвените проценти и забавянето на инфлацията.
  - [5c937e64-8d2e-443a-917e-79f66a222f5e] Борисов съжалява за милитаризацията на Черно море, където вместо платноходки и газови тръби има крайцери и подводници.
  - [0d8c2421-0c99-45ca-ad3b-484b1d51ea71] Шегата настрана, за всеки случай се огледахме.
dev: asli SUBJ salah di mayoritas seed M-W = 27
  - [1945161b-3ca7-40c6-9196-19e9f4b33264] Накрая останаха съмнителни 12 човека.
  - [555f7e3f-c51e-44df-8f7c-623c0e4c8f51] Освен доброто си участие в Сливен, Катрин Кирилова е била отлично подготвена и на Олимпиадата по немски език, организирана от посолството на Германия.
  - [f8023301-c19b-40eb-8d89-f62bbb67fa33] В продължение на месеци тя не приемаше никакви оферти за участия, от немай къде пусна албум, но без да си прави труда да снима много клипове.
  - [c70c99e6-742c-444f-8f9a-d4d4a9c5fa38] 8. "Тръните на кактуса са листа, непозволяващи да се ебават с тях" - Далай Лама.
  - [0f98a924-b4d1-4079-8d8b-38691533db6c] Във вестника "Бърз неутрон" на Белоярската АЕЦ за "ремонта" след първите му седмица по-нататък вече следва гробно мълчание.
dev: sentimen memperbaiki 4, merusak 5
devtest: asli OBJ salah di mayoritas seed M-W = 26
  - [b30e2eab-de6f-4951-9d90-03b7f14b388c] Следователно си струва да се ограничат такива предварителни анализи и дори да се стъпи на твърдо – нещо да се коригира, нещо да се уточни, нещо да се преразгледа.
  - [438a0b85-43bb-48f6-9645-48460f4879ef] Думите са едно нещо, делата – друго.
  - [88d84ecb-f86b-4821-b838-d5389b9f7c61] В това пророчествата на православни, протестанти, юдеи и мюсюлмани се припокриват: Армагедон ще се случи в непосредствена близост до Светите земи.
  - [9bb54fcc-04a3-4232-9117-0234b9a1029a] Следователно Третата световна война в известен смисъл ще бъде директно насочена срещу него.
  - [7428703f-96d6-4107-bc86-27a9a2401632] Либерализмът е тяхна идеология.
devtest: asli SUBJ salah di mayoritas seed M-W = 27
  - [df3b4657-c55f-40b7-811b-8db864728fd9] Инициаторите на използването му не са предвидили реакцията на американския президент Доналд Тръмп.
  - [77217cce-4639-4607-9c68-3ad888699205] Но съществува подобен влак, което вероятно е предизвикало провокацията със самолета, и то по време на Страстната седмица.
  - [608a9cd1-1e5c-4734-bb0e-8dc9f409f77c] Там може и да се разстрелят, защото отговорността е лична.
  - [29f940bf-ad95-4a27-aab5-53e5c7cdb2e5] Турците споменаха нещо, че кюрдите имат пръст.
  - [9c3221cd-ae1a-43df-99a8-8916a51c5986] CFR биха действали по друг начин.
devtest: sentimen memperbaiki 7, merusak 8