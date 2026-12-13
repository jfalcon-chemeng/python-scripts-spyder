"""
ESTIMACION DE PROPIEDADES CRITICAS DE SUSTANCIAS PURAS (Tc, Pc, Vc)
Por tres metodos de contribucion de grupos (Poling, Prausnitz, O'Connell,
"The Properties of Gases and Liquids", 5a ed., Cap. 2):

  1. Joback                         (Ecs. 2-2.1 a 2-2.3)
  2. Constantinou-Gani (1er y 2o orden)   (Ecs. 2-2.5 a 2-2.7)
  3. Marrero-Pardillo               (Ecs. 2-2.10 a 2-2.12, Tabla 2-5)

El programa pide los grupos de cada metodo y presenta una tabla comparativa.
Solo usa el modulo estandar 'math' (funciona en Pydroid 3).
"""
import math

R_CC_BAR = 83.1446      # cm3*bar/(mol*K)

# ===================== JOBACK (41 grupos) =====================
# (nombre, tc, pc, vc, tb, atomos{elemento:n})
JOBACK = [
 ("-CH3",                      0.0141, -0.0012, 65.0, 23.58, {"C":1,"H":3}),
 ("-CH2-",                     0.0189,  0.0000, 56.0, 22.88, {"C":1,"H":2}),
 (">CH-",                      0.0164,  0.0020, 41.0, 21.74, {"C":1,"H":1}),
 (">C<",                       0.0067,  0.0043, 27.0, 18.25, {"C":1}),
 ("=CH2",                      0.0113, -0.0028, 56.0, 18.18, {"C":1,"H":2}),
 ("=CH-",                      0.0129, -0.0006, 46.0, 24.96, {"C":1,"H":1}),
 ("=C<",                       0.0117,  0.0011, 38.0, 24.14, {"C":1}),
 ("=C=",                       0.0026,  0.0028, 36.0, 26.15, {"C":1}),
 ("≡CH",                       0.0027, -0.0008, 46.0,  9.20, {"C":1,"H":1}),
 ("≡C-",                       0.0020,  0.0016, 37.0, 27.38, {"C":1}),
 ("-CH2- (anillo)",            0.0100,  0.0025, 48.0, 27.15, {"C":1,"H":2}),
 (">CH- (anillo)",             0.0122,  0.0004, 38.0, 21.78, {"C":1,"H":1}),
 (">C< (anillo)",              0.0042,  0.0061, 27.0, 21.32, {"C":1}),
 ("=CH- (anillo) [=CH(ds)]",   0.0082,  0.0011, 41.0, 26.73, {"C":1,"H":1}),
 ("=C< (anillo) [=C(ds)]",     0.0143,  0.0008, 32.0, 31.01, {"C":1}),
 ("-F",                        0.0111, -0.0057, 27.0, -0.03, {"F":1}),
 ("-Cl",                       0.0105, -0.0049, 58.0, 38.13, {"Cl":1}),
 ("-Br",                       0.0133,  0.0057, 71.0, 66.86, {"Br":1}),
 ("-I",                        0.0068, -0.0034, 97.0, 93.84, {"I":1}),
 ("-OH (alcohol)",             0.0741,  0.0112, 28.0, 92.88, {"O":1,"H":1}),
 ("-OH (fenol) [ACOH]",        0.0240,  0.0184,-25.0, 76.34, {"O":1,"H":1}),
 ("-O- (sin anillo)",          0.0168,  0.0015, 18.0, 22.42, {"O":1}),
 ("-O- (anillo)",              0.0098,  0.0048, 13.0, 31.22, {"O":1}),
 (">C=O (sin anillo)",         0.0380,  0.0031, 62.0, 76.75, {"C":1,"O":1}),
 (">C=O (anillo)",             0.0284,  0.0028, 55.0, 94.97, {"C":1,"O":1}),
 ("O=CH- (aldehido)",          0.0379,  0.0030, 82.0, 72.24, {"C":1,"H":1,"O":1}),
 ("-COOH (acido)",             0.0791,  0.0077, 89.0,169.09, {"C":1,"O":2,"H":1}),
 ("-COO- (ester)",             0.0481,  0.0005, 82.0, 81.10, {"C":1,"O":2}),
 ("=O (otros)",                0.0143,  0.0101, 36.0,-10.50, {"O":1}),
 ("-NH2",                      0.0243,  0.0109, 38.0, 73.23, {"N":1,"H":2}),
 (">NH (sin anillo)",          0.0295,  0.0077, 35.0, 50.17, {"N":1,"H":1}),
 (">NH (anillo)",              0.0130,  0.0114, 29.0, 52.82, {"N":1,"H":1}),
 (">N- (sin anillo)",          0.0169,  0.0074,  9.0, 11.74, {"N":1}),
 ("-N= (sin anillo)",          0.0255, -0.0099, None, 74.60, {"N":1}),
 ("-N= (anillo)",              0.0085,  0.0076, 34.0, 57.55, {"N":1}),
 ("=NH",                       None,    None,   None, 83.08, {"N":1,"H":1}),
 ("-CN",                       0.0496, -0.0101, 91.0,125.66, {"C":1,"N":1}),
 ("-NO2",                      0.0437,  0.0064, 91.0,152.54, {"N":1,"O":2}),
 ("-SH",                       0.0031,  0.0084, 63.0, 63.56, {"S":1,"H":1}),
 ("-S- (sin anillo)",          0.0119,  0.0049, 54.0, 68.78, {"S":1}),
 ("-S- (anillo)",              0.0019,  0.0051, 38.0, 52.10, {"S":1}),
]
MASAS = {"C":12.011,"H":1.008,"O":15.999,"N":14.007,"S":32.06,
         "F":18.998,"Cl":35.45,"Br":79.904,"I":126.904}

# ===================== CONSTANTINOU-GANI =====================
CG_NOM1 = ["CH3","CH2","CH","C","CH2=CH","CH=CH","CH2=C","CH=C","C=C","CH2=C=CH",
 "ACH","AC","ACCH3","ACCH2","ACCH","OH","ACOH","CH3CO","CH2CO","CHO","CH3COO",
 "CH2COO","HCOO","CH3O","CH2O","CH-O","FCH2O","CH2NH2","CHNH2","CH3NH","CH2NH",
 "CHNH","CH3N","CH2N","ACNH2","C5H4N","C5H3N","CH2CN","COOH","CH2Cl","CHCl","CCl",
 "CHCl2","CCl2","CCl3","ACCl","CH2NO2","CHNO2","ACNO2","CH2SH","I","Br","CH≡C",
 "C≡C","Cl-(C=C)","ACF","HCON(CH2)2","CF3","CF2","CF","COO","CCl2F","HCClF",
 "CClF2","F (otros)","CONH2","CONHCH3","CONHCH2","CON(CH3)2","CONCH3CH2",
 "CON(CH2)2","C2H5O2","C2H4O2","CH3S","CH2S","CHS","C4H3S","C4H2S"]
CG_NOM2 = ["CH(CH3)2","C(CH3)3","CH(CH3)CH(CH3)","CH(CH3)C(CH3)2","C(CH3)2C(CH3)2",
 "anillo 3 miembros","anillo 4 miembros","anillo 5 miembros","anillo 6 miembros",
 "anillo 7 miembros","CHn=CHm-CHp=CHk","CH3-CHm=CHn","CH2-CHm=CHn","CH-CHm=CHn",
 "cadena lateral alicíclica Ccíclico-Cm","CH3CH3","CHCHO o CCHO","CH3COCH2",
 "CH3COCH o CH3COC","Ccíclico=O","ACCHO","CHCOOH o CCOOH","ACCOOH",
 "CH3COOCH o CH3COOC","COCH2COO o COCHCOO o COCCOO","CO-O-CO","ACCOO","CHOH","COH",
 "CHm(OH)CHn(OH)","CHm cíclico-OH","CHn(OH)CHm(NHp)","CHm(NH2)CHn(NH2)",
 "CHm cíclico-NHp-CHn cíclico","CHn-O-CHm=CHp","AC-O-CHm","CHm cíclico-S-CHn cíclico",
 "CHn=CHm-F","CHn=CHm-Br","CHn=CHm-I","ACBr","ACI","CHm(NH2)-COOH"]
CG_TC = [1.6781, 3.4920, 4.0330, 4.8823, 5.0146, 7.3691, 6.5081, 8.9582,
 11.3764, 9.9318, 3.7337, 14.6409, 8.2130, 10.3239, 10.4664,
 9.7292, 25.9145, 13.2896, 14.6273, 10.1986, 12.5965, 13.8116,
 11.6057, 6.4737, 6.0723, 5.0663, 9.5059, 12.1726, 10.2075,
 9.8544, 10.4677, 7.2121, 7.6924, 5.5172, 28.7570, 29.1528,
 27.9464, 20.3781, 23.7593, 11.0752, 10.8632, 11.3959, 16.3945,
 0, 18.5875, 14.1565, 24.7369, 23.2050, 34.5870, 13.8058,
 17.3947, 10.5371, 7.5433, 11.4501, 5.4334, 2.8977, 0, 2.4778,
 1.7399, 3.5192, 12.1084, 9.8408, 0, 4.8923, 1.5974, 65.1053, 0,
 0, 36.1403, 0, 0, 17.9668, 0, 14.3969, 17.7916, 0, 0, 0,
 -0.5334, -0.5143, 1.0699, 1.9886, 5.8254, -2.3305, -1.2978,
 -0.6785, 0.8479, 3.6714, 0.4402, 0.0167, -0.5231, -0.3850,
 2.1160, 2.0427, -1.5826, 0.2996, 0.5018, 2.9571, 1.1696,
 -1.7493, 6.1279, -1.3406, 2.5413, -2.7617, -3.4235, -2.8035,
 -3.5442, 5.4941, 0.3233, 5.4864, 2.0699, 2.1345, 1.0159,
 -5.3307, 4.4847, -0.4996, -1.9334, 0, -2.2974, 2.8907, 0]
CG_PC = [0.019904, 0.010558, 0.001315, -0.010404, 0.025014, 0.017865,
 0.022319, 0.012590, 0.002044, 0.031270, 0.007542, 0.002136,
 0.019360, 0.012200, 0.002769, 0.005148, -0.007444, 0.025073,
 0.017841, 0.014091, 0.029020, 0.021836, 0.013797, 0.020440,
 0.015135, 0.009857, 0.009011, 0.012558, 0.010694, 0.012589,
 0.010390, -0.000462, 0.015874, 0.004917, 0.001120, 0.029565,
 0.025653, 0.036133, 0.011507, 0.019789, 0.011360, 0.003086,
 0.026808, 0, 0.034935, 0.013135, 0.020974, 0.012241, 0.015050,
 0.013572, 0.002753, -0.001771, 0.014827, 0.004115, 0.016004,
 0.013027, 0, 0.044232, 0.012884, 0.004673, 0.011294, 0.035446,
 0, 0.039004, 0.014434, 0.004266, 0, 0, 0.040149, 0, 0, 0.025435,
 0, 0.016048, 0.011105, 0, 0, 0, 0.000488, 0.001410, -0.001849,
 -0.005198, -0.013230, 0.003714, 0.001171, 0.000424, 0.002257,
 -0.009799, 0.004186, -0.000183, 0.003538, 0.005675, -0.002546,
 0.005175, 0.003659, 0.001474, -0.002303, 0.003818, -0.002481,
 0.004920, 0.000344, 0.000659, 0.001067, -0.004877, -0.000541,
 -0.004393, 0.000178, 0.005052, 0.006917, 0.001408, 0.002148,
 -0.005947, -0.000878, -0.002249, 0, 0.000319, -0.004305,
 0.009027, 0.008247, 0]
CG_VC = [0.07504, 0.05576, 0.03153, -0.00034, 0.11648, 0.09541, 0.09183,
 0.07327, 0.07618, 0.14831, 0.04215, 0.03985, 0.10364, 0.10099,
 0.07120, 0.03897, 0.03162, 0.13396, 0.11195, 0.08635, 0.15890,
 0.13649, 0.10565, 0.08746, 0.07286, 0.05865, 0.06858, 0.13128,
 0.07527, 0.12152, 0.09956, 0.09165, 0.12598, 0.06705, 0.06358,
 0.24831, 0.17027, 0.15831, 0.10188, 0.11564, 0.10350, 0.07922,
 0.16951, 0, 0.21031, 0.10158, 0.16531, 0.14227, 0.14258,
 0.10252, 0.10814, 0.08281, 0.09331, 0.07627, 0.05687, 0.05672,
 0, 0.11480, 0.09519, 0, 0.08588, 0.18212, 0, 0.14753, 0.03783,
 0.14431, 0, 0, 0.25031, 0, 0, 0.16754, 0, 0.13021, 0.11650, 0,
 0, 0, 0.00400, 0.00572, -0.00398, -0.01081, -0.02300, -0.00014,
 -0.00851, -0.00866, 0.01636, -0.02700, -0.00781, -0.00098,
 0.00281, 0.00826, -0.01755, 0.00227, -0.00664, -0.00510,
 -0.00122, -0.01966, 0.00664, 0.00559, -0.00415, -0.00293,
 -0.00591, -0.00144, 0.02605, -0.00777, 0.01511, 0.00397,
 -0.02297, 0.00433, 0.00580, -0.01380, 0.00297, -0.00045, 0,
 -0.00596, 0.00507, 0, -0.00832, -0.00341, 0]
# La lista de Pc de la fuente tiene 120 valores (Tc y Vc tienen 121). Hasta el indice 116 el
# alineamiento esta verificado (CHOH y COH con el Ejemplo 2-3 y ceros coincidentes); los
# ultimos 4 grupos de 2o orden (117-120) quedan SIN DATO de Pc.
CG_PC = CG_PC[:117] + [0, 0, 0, 0]
assert len(CG_NOM1)==78 and len(CG_NOM2)==43
assert len(CG_TC)==len(CG_PC)==len(CG_VC)==121, (len(CG_TC),len(CG_PC),len(CG_VC))
_MP_TXT = """
1|CH3- & CH3-|-0.0213|-0.0618|123.2|113.12
2|CH3- & -CH2-|-0.0227|-0.0430|88.6|194.25
3|CH3- & >CH-|-0.0223|-0.0376|78.4|194.27
4|CH3- & >C<|-0.0189|-0.0354|69.8|186.41
5|CH3- & =CH-|0.8526|0.0654|81.5|137.18
6|CH3- & =C<|0.1792|0.0851|57.7|182.20
7|CH3- & ≡C-|0.3818|-0.2320|65.8|194.40
8|CH3- & >CH- [r]|-0.0214|-0.0396|58.3|176.16
9|CH3- & >C< [r]|0.1117|-0.0597|49.0|180.60
10|CH3- & =C< [r]|0.0987|-0.0746|71.7|145.56
11|CH3- & F-|-0.0370|-0.0345|88.1|160.83
12|CH3- & Cl-|-0.9141|-0.0231|113.8|453.70
13|CH3- & Br-|-0.9166|-0.0239|*|758.44
14|CH3- & I-|-0.9146|-0.0241|*|1181.44
15|CH3- & -OH|-0.0876|-0.0180|92.9|736.93
16|CH3- & -O-|-0.0205|-0.0321|66.0|228.01
17|CH3- & >CO|-0.0362|-0.0363|88.9|445.61
18|CH3- & -CHO|-0.0606|-0.0466|128.9|636.49
19|CH3- & -COOH|-0.0890|-0.0499|145.9|1228.84
20|CH3- & -COO[-]|0.0267|0.1462|93.3|456.92
21|CH3- & [-]COO-|-0.0974|-0.2290|108.2|510.65
22|CH3- & -NH2|-0.0397|-0.0288|*|443.76
23|CH3- & -NH-|-0.0313|-0.0317|*|293.86
24|CH3- & >N-|-0.0199|-0.0348|76.3|207.75
25|CH3- & -CN|-0.0766|-0.0507|147.9|891.15
26|CH3- & -NO2|-0.0591|-0.0385|148.1|1148.58
27|CH3- & -SH|-0.9192|-0.0244|119.7|588.31
28|CH3- & -S-|-0.0181|-0.0305|87.9|409.85
29|-CH2- & -CH2-|-0.0206|-0.0272|56.6|244.88
30|-CH2- & >CH-|-0.0134|-0.0219|40.2|244.14
31|-CH2- & >C<|-0.0098|-0.0162|32.0|273.26
32|-CH2- & =CH-|0.8636|0.0818|50.7|201.80
33|-CH2- & =C<|0.1874|0.1010|24.0|242.47
34|-CH2- & ≡C-|0.4160|-0.2199|33.9|207.49
35|-CH2- & >CH- [r]|-0.0149|-0.0265|31.9|238.81
36|-CH2- & >C< [r]|0.1193|-0.0423|*|260.00
37|-CH2- & =C< [r]|0.1012|-0.0626|52.1|167.85
38|-CH2- & F-|-0.0255|-0.0161|49.3|166.59
39|-CH2- & Cl-|-0.0162|-0.0150|80.8|517.62
40|-CH2- & Br-|-0.0205|-0.0140|101.3|875.85
41|-CH2- & I-|-0.0210|-0.0214|*|1262.80
42|-CH2- & -OH|-0.0786|-0.0119|45.2|673.24
43|-CH2- & -O-|-0.0205|-0.0184|34.5|243.37
44|-CH2- & >CO|-0.0256|-0.0204|62.3|451.27
45|-CH2- & -CHO|-0.0267|-0.0210|106.1|648.70
46|-CH2- & -COOH|-0.0932|-0.0253|114.0|1280.39
47|-CH2- & -COO[-]|0.0276|0.1561|69.9|475.65
48|-CH2- & [-]COO-|-0.0993|-0.2150|79.1|541.29
49|-CH2- & -NH2|-0.0301|-0.0214|63.3|452.30
50|-CH2- & -NH-|-0.0248|-0.0203|49.4|314.71
51|-CH2- & >N-|-0.0161|-0.0170|32.7|240.08
52|-CH2- & -CN|-0.0654|-0.0329|113.5|869.18
53|-CH2- & -SH|-0.0137|-0.0163|93.3|612.31
54|-CH2- & -S-|-0.0192|-0.0173|57.9|451.03
55|>CH- & >CH-|-0.0039|-0.0137|18.3|291.41
56|>CH- & >C<|0.0025|-0.0085|8.6|344.06
57|>CH- & =CH-|0.8547|0.0816|48.9|179.96
58|>CH- & =C<|0.1969|0.1080|4.3|249.10
59|>CH- & >CH- [r]|0.0025|-0.0168|*|295.33
60|>CH- & =C< [r]|0.1187|-0.0556|*|132.66
61|>CH- & F-|-0.0200|-0.0147|37.7|68.80
62|>CH- & Cl-|-0.0142|-0.0131|68.6|438.47
63|>CH- & -OH|-0.0757|-0.0093|45.6|585.99
64|>CH- & -O-|-0.0162|-0.0155|23.7|215.94
65|>CH- & >CO|-0.0194|-0.0112|39.3|434.45
66|>CH- & -CHO|-0.0406|-0.0280|92.2|630.07
67|>CH- & [-]COO-|-0.0918|-0.2098|72.3|497.58
68|>CH- & -COOH|-0.1054|-0.0358|110.2|1270.16
69|>CH- & -NH2|-0.0286|-0.0212|39.2|388.44
70|>CH- & -NH-|-0.0158|-0.0162|*|260.32
71|>C< & >C<|0.0084|0.0002|22.7|411.56
72|>C< & =CH-|0.8767|0.0953|23.4|286.30
73|>C< & =C<|0.2061|0.1109|8.8|286.42
74|>C< & >C< [r]|0.0207|0.0213|*|456.90
75|>C< & >CH- [r]|0.0049|-0.0111|*|340.00
76|>C< & =C< [r]|0.1249|-0.0510|*|188.99
77|>C< & F-|-0.0176|-0.0161|30.0|-16.64
78|>C< & Cl-|-0.0133|-0.0129|63.7|360.79
79|>C< & Br-|-0.0084|-0.0121|85.7|610.26
80|>C< & -OH|-0.0780|-0.0094|40.6|540.38
81|>C< & -O-|-0.0156|-0.0103|40.8|267.26
82|>C< & >CO|-0.0114|-0.0085|62.1|373.71
83|>C< & -COOH|-0.1008|-0.0455|89.0|1336.54
84|[=]CH2 & [=]CH2|-0.9129|-0.0476|105.3|51.13
85|[=]CH2 & -CH[=]|-0.8933|-0.1378|77.4|205.73
86|[=]CH2 & >C[=]|-0.4158|-0.2709|99.2|245.27
87|[=]CH2 & =C[=]|-0.0123|-0.0239|68.4|183.55
88|-CH[=] & -CH[=]|-1.7660|-0.2291|47.8|334.64
89|-CH[=] & >C[=]|-1.2909|-0.3613|73.6|354.41
90|-CH[=] & =C[=]|-0.8945|-0.1202|43.6|316.46
91|=CH- & =CH-|1.7377|0.1944|42.1|174.18
92|=CH- & =C<|1.0731|0.2146|16.6|228.38
93|=CH- & ≡C-|1.2865|-0.1087|*|174.39
94|=CH- & =C< [r]|0.9929|0.0533|*|184.20
95|=CH- & F-|0.8623|0.0929|41.4|5.57
96|=CH- & Cl-|0.8613|0.0919|68.7|370.60
97|=CH- & -O-|0.8565|0.0947|36.4|204.81
98|=CH- & -CHO|0.8246|0.0801|*|658.53
99|=CH- & -COOH|0.7862|0.0806|107.4|1245.86
100|=CH- & -COO[-]|0.8818|0.2743|55.2|423.86
101|=CH- & [-]COO-|0.7780|-0.1007|64.1|525.35
102|=CH- & -CN|0.8122|0.0771|107.4|761.36
103|>C[=] & >C[=]|-0.8155|-0.4920|93.7|399.58
104|>C[=] & =C[=]|-0.4009|-0.2502|58.1|321.02
105|=C< & =C< [r]|0.3043|0.0705|*|250.88
106|=C< & F-|0.1868|0.1064|14.6|-37.99
107|=C< & Cl-|0.1886|0.1102|43.3|367.05
108|=C[=] & O[=]|-0.0159|-0.0010|51.4|160.42
109|CH[≡] & CH[≡]|-0.0288|-0.0226|87.6|120.85
110|CH[≡] & -C[≡]|-0.4222|0.1860|73.1|222.40
111|-C[≡] & -C[≡]|-0.7958|0.3933|64.3|333.26
112|-CH2- [r] & -CH2- [r]|-0.0098|-0.0221|47.2|201.89
113|-CH2- [r] & >CH- [r]|-0.0093|-0.0181|47.5|209.40
114|-CH2- [r] & >C< [r]|-0.1386|0.0081|49.9|182.74
115|-CH2- [r] & =CH- [r]|0.0976|-0.1034|42.5|218.07
116|-CH2- [r] & =C< [r]|0.1089|-0.0527|*|106.21
117|-CH2- [r] & -O- [r]|-0.0092|-0.0119|29.2|225.52
118|-CH2- [r] & >CO [r]|-0.0148|-0.0177|50.7|451.74
119|-CH2- [r] & -NH- [r]|-0.0139|-0.0127|38.8|283.55
120|-CH2- [r] & -S- [r]|-0.0071|*|*|424.13
121|>CH- [r] & >CH- [r]|-0.0055|-0.0088|33.9|210.66
122|>CH- [r] & >C< [r]|-0.1341|0.0162|*|220.24
123|>CH- [r] & >CH- [rr]|*|*|*|254.50
124|>CH- [r] & >C[=] [rr]|*|*|*|184.36
125|>CH- [r] & -O- [r]|-0.0218|-0.0091|19.2|169.17
126|>CH- [r] & -OH|-0.0737|-0.0220|*|597.82
127|>C< [r] & >C< [r]|0.0329|-0.0071|36.2|348.23
128|>C< [r] & =C< [r]|*|*|*|111.51
129|>C< [r] & F-|-0.0314|-0.0119|18.4|-41.35
130|-CH[=] [r] & -CH[=] [r]|-0.2246|0.1542|36.5|112.00
131|-CH[=] [r] & >C[=] [r]|-0.3586|0.1490|34.4|291.15
132|-CH[=] [r] & -N[=] [r]|0.3913|0.1356|8.3|221.55
133|=CH- [r] & =CH- [r]|0.2089|-0.1822|39.3|285.07
134|=CH- [r] & =C< [r]|0.2190|-0.1324|29.8|237.22
135|=CH- [r] & -O- [r]|0.1000|-0.0900|40.3|171.59
136|=CH- [r] & -NH- [r]|0.0947|*|*|420.54
137|=CH- [r] & =N- [r]|-0.4067|-0.1491|65.9|321.44
138|=CH- [r] & -S- [r]|0.1027|-0.0916|40.8|348.00
139|>C[=] [r] & >C[=] [r]|-0.4848|0.1432|37.8|477.77
140|>C[=] [r] & -N[=] [r]|0.2541|*|*|334.09
141|=C< [r] & =C< [r]|0.2318|-0.0809|20.6|180.07
142|=C< [r] & =C< [rr]|0.2424|-0.0792|51.7|123.05
143|=C< [r] & -O- [r]|0.1104|-0.0374|-0.3|134.23
144|=C< [r] & =N- [r]|-0.3972|-0.0971|35.6|174.31
145|=C< [r] & F-|0.1069|-0.0504|23.7|-48.79
146|=C< [r] & Cl-|0.1028|-0.0512|60.3|347.33
147|=C< [r] & Br-|0.1060|-0.0548|83.2|716.23
148|=C< [r] & I-|0.1075|-0.0514|110.2|1294.98
149|=C< [r] & -OH|0.0931|-0.0388|8.5|456.25
150|=C< [r] & -O-|0.0997|-0.0523|*|199.70
151|=C< [r] & >CO|0.1112|-0.0528|46.3|437.51
152|=C< [r] & -CHO|0.0919|-0.0597|*|700.06
153|=C< [r] & -COOH|0.0313|-0.0684|100.2|1232.55
154|=C< [r] & [-]COO-|0.0241|-0.2573|55.2|437.78
155|=C< [r] & -NH2|0.0830|-0.0579|33.2|517.75
156|=C< [r] & -NH-|0.0978|-0.0471|*|411.29
157|=C< [r] & >N-|0.0938|-0.0462|*|422.51
158|=C< [r] & -CN|0.0768|-0.0625|*|682.19
159|Cl- & >CO|-0.0191|-0.0125|84.0|532.24
160|[-]COO- & [-]COO-|-0.1926|-0.0878|*|1012.51
161|-O- [r] & =N- [r]|-0.5728|*|*|382.25
162|>CO & -O-|-0.3553|-0.0176|*|385.36
163|-H & -CHO|-0.0422|-0.0123|*|387.17
164|-H & -COOH|-0.0690|*|*|1022.45
165|-H & [-]COO-|-0.0781|-0.1878|51.2|298.12
166|-NH- & -NH2|-0.0301|*|*|673.59
167|-S- & -S-|-0.0124|*|*|597.59
"""
def _f(x):
    return None if x.strip() == "*" else float(x)
MP = []
for _ln in _MP_TXT.strip().splitlines():
    _p = _ln.split("|")
    MP.append((int(_p[0]), _p[1], _f(_p[2]), _f(_p[3]), _f(_p[4]), _f(_p[5])))
assert [m[0] for m in MP] == list(range(1, 168))


# ===================== FACTOR ACENTRICO =====================
# Contribuciones w1k y w2j transcritas de las Tablas C-2 y C-3
# de Poling, Prausnitz y O'Connell (5a ed.). None = grupo sin dato tabulado.
# Se conserva el mismo orden de CG_NOM1 y CG_NOM2.
CG_W1 = [
 0.296, 0.147, -0.071, -0.351, 0.408, 0.252, 0.223, 0.235, -0.210, 0.152,
 0.027, 0.334, 0.146, -0.088, 1.524, 0.737, 1.015, 0.633, 0.963, 1.133,
 0.756, 0.765, 0.526, 0.442, 0.218, 0.509, 0.800, None, 0.953, 0.550,
 0.386, 0.384, 0.075, 0.793, None, None, None, None, None, None,
 None, None, None, None, None, None, None, None, None, None,
 None, None, None, None, None, None, None, None, None, None,
 None, None, None, None, None, None, None, None, None, None,
 None, None, None, None, None, None, None, None
]
CG_W2 = [
 0.01740, 0.01922, -0.00475, -0.02883, -0.08632, 0.17563, 0.22216,
 0.16284, -0.03065, -0.02094, 0.01648, 0.00619, -0.01150, 0.02778,
 -0.11024, -0.11240, None, -0.20789, -0.16571, None, None, 0.08774,
 None, -0.26623, None, 0.91939, None, None, None, None, None, None,
 None, None, None, None, None, None, None, None, None, None, None
]
assert len(CG_W1) == 78 and len(CG_W2) == 43

def ambrose_walton(Tb, Tc, Pc):
    """Factor acentrico por Ambrose-Walton, Ec. 2-3.3 / 7-4.2-7-4.3.
    Tb y Tc en K; Pc en bar."""
    if not (Tb and Tc and Pc and Tb > 0 and Tc > 0 and Pc > 0):
        return None
    Tr = Tb / Tc
    if not 0 < Tr < 1:
        return None
    tau = 1.0 - Tr
    f0 = (-5.97616*tau + 1.29874*tau**1.5 - 0.60394*tau**2.5
          - 1.06841*tau**5) / Tr
    f1 = (-5.03365*tau + 1.11505*tau**1.5 - 5.41217*tau**2.5
          - 7.46628*tau**5) / Tr
    if abs(f1) < 1e-14:
        return None
    return -(math.log(Pc / 1.01325) + f0) / f1

def constantinou_gani_omega(c1, c2=None, W=0):
    """Factor acentrico C-G: 0.4085*[ln(sum(N*w1)+W*sum(M*w2)+1.1507)]^(1/0.5050).
    Devuelve None si falta alguna contribucion de un grupo seleccionado."""
    total = 0.0
    for k, n in (c1 or {}).items():
        v = CG_W1[k-1]
        if v is None:
            return None
        total += n*v
    if W:
        for j, n in (c2 or {}).items():
            v = CG_W2[j-1]
            if v is None:
                return None
            total += n*v
    arg = total + 1.1507
    if arg <= 0:
        return None
    return 0.4085 * math.log(arg)**(1.0/0.5050)


# ============================================================
#  CALCULOS
# ============================================================
def joback(cuentas, Tb=None):
    """cuentas: {numero_de_grupo(1-41): cantidad}. Tb: K (experimental) o None."""
    s = {"tc": 0.0, "pc": 0.0, "vc": 0.0, "tb": 0.0}
    falta = set()
    atomos = {}
    for k, n in cuentas.items():
        nom, tc, pc, vc, tb, at = JOBACK[k - 1]
        for lab, v in (("tc", tc), ("pc", pc), ("vc", vc)):
            if v is None:
                falta.add(lab)
            else:
                s[lab] += n * v
        s["tb"] += n * tb
        for el, m in at.items():
            atomos[el] = atomos.get(el, 0) + n * m
    natomos = sum(atomos.values())
    masa = sum(MASAS[el] * m for el, m in atomos.items())
    Tb_est = 198.0 + s["tb"]
    Tb_u = Tb if Tb else Tb_est
    r = {"Tb_est": Tb_est, "Tb_usada": Tb_u, "natomos": natomos, "masa": masa,
         "Tc": None, "Pc": None, "Vc": None}
    if "tc" not in falta:
        den = 0.584 + 0.965 * s["tc"] - s["tc"] ** 2
        if den > 0:
            r["Tc"] = Tb_u / den
    if "pc" not in falta:
        b = 0.113 + 0.0032 * natomos - s["pc"]
        if b > 0:
            r["Pc"] = b ** -2
    if "vc" not in falta:
        r["Vc"] = 17.5 + s["vc"]
    return r


def _cg_suma(arr, c1, c2, W):
    """Suma de contribuciones; None si algun grupo usado no tiene dato (valor 0)."""
    tot = 0.0
    for k, n in c1.items():
        v = arr[k - 1]
        if v == 0:
            return None
        tot += n * v
    if W:
        for j, n in c2.items():
            v = arr[77 + j]
            if v == 0:
                return None
            tot += n * v
    return tot


def constantinou_gani(c1, c2, W):
    """c1: {1-78: n} primer orden; c2: {1-43: n} segundo orden; W=0 o 1."""
    r = {"Tc": None, "Pc": None, "Vc": None}
    s = _cg_suma(CG_TC, c1, c2, W)
    if s is not None and s > 0:
        r["Tc"] = 181.128 * math.log(s)
    s = _cg_suma(CG_PC, c1, c2, W)
    if s is not None and abs(s + 0.10022) > 1e-12:
        r["Pc"] = (s + 0.10022) ** -2 + 1.3705
    s = _cg_suma(CG_VC, c1, c2, W)
    if s is not None:
        r["Vc"] = (s - 0.00435) * 1000.0
    return r


def marrero_pardillo(cuentas, natomos, Tb=None, masa=None, Tb_joback=None):
    """cuentas: {par(1-167): n}. Devuelve dict con Tb usada y su origen."""
    s = {"tc": 0.0, "pc": 0.0, "vc": 0.0, "tb": 0.0}
    falta = set()
    for k, n in cuentas.items():
        _, _, tc, pc, vc, tb = MP[k - 1]
        for lab, v in (("tc", tc), ("pc", pc), ("vc", vc)):
            if v is None:
                falta.add(lab)
            else:
                s[lab] += n * v
        s["tb"] += n * tb
    Tb_est = None
    if masa:
        Tb_est = 156.00 + masa ** -0.404 * s["tb"]
    if Tb:
        Tb_u, origen = Tb, "exp."
    elif Tb_est is not None:
        Tb_u, origen = Tb_est, "est. MP"
    elif Tb_joback is not None:
        Tb_u, origen = Tb_joback, "est. Joback"
    else:
        Tb_u, origen = None, "sin Tb"
    r = {"Tb_usada": Tb_u, "Tb_origen": origen, "Tb_est": Tb_est,
         "Tc": None, "Pc": None, "Vc": None}
    if "tc" not in falta and Tb_u:
        den = 0.5851 - 0.9286 * s["tc"] - s["tc"] ** 2
        if den > 0:
            r["Tc"] = Tb_u / den
    if "pc" not in falta and natomos:
        b = 0.1285 - 0.0059 * natomos - s["pc"]
        if b > 0:
            r["Pc"] = b ** -2
    if "vc" not in falta:
        r["Vc"] = 25.1 + s["vc"]
    return r


# ============================================================
#  ENTRADA DE DATOS
# ============================================================
def pedir_num(msg, opcional=True):
    while True:
        t = input(msg).strip().replace(",", ".")
        if t == "" and opcional:
            return None
        try:
            x = float(t)
            if x > 0:
                return x
        except ValueError:
            pass
        print("  -> Valor no valido" + (" (Enter para omitir)." if opcional else "."))


def listar(items, filtro=""):
    f = filtro.lower()
    n = 0
    for num, texto in items:
        if f in texto.lower():
            print(f"  {num:>3}  {texto}")
            n += 1
    if n == 0:
        print("  (sin coincidencias)")


def leer_grupos(titulo, items, encabezado):
    """items: [(numero, texto)]. Devuelve {numero: cantidad} o None si se omite."""
    validos = {num: texto for num, texto in items}
    print("\n" + "-" * 72)
    print(f" {titulo}")
    print("-" * 72)
    t = input("¿Ingresar grupos de este método? (Enter = sí, n = omitir): ").strip().lower()
    if t.startswith("n"):
        return None
    print("Escriba:  número [cantidad]   (ej. '14 4' = grupo 14, cuatro veces)")
    print("  ?  lista todos   |   ?texto  busca   |   cantidad 0 borra   |   Enter = terminar")
    print("  " + encabezado)
    cuentas = {}
    while True:
        t = input("  > ").strip()
        if t == "":
            if cuentas:
                break
            print("  (ingrese al menos un grupo, o escriba 'n' para omitir el método)")
            continue
        if t.lower() == "n":
            return None
        if t.startswith("?"):
            listar(items, t[1:].strip())
            continue
        partes = t.replace(",", " ").split()
        try:
            num = int(partes[0])
            cant = int(partes[1]) if len(partes) > 1 else 1
        except ValueError:
            print("  -> Formato no válido.")
            continue
        if num not in validos or cant < 0:
            print("  -> Número fuera de rango o cantidad negativa.")
            continue
        if cant == 0:
            cuentas.pop(num, None)
            print(f"  - eliminado: {validos[num].split('  ')[0]}")
        else:
            cuentas[num] = cant
            print(f"  + {cant} x {validos[num].split('  ')[0]}")
    return cuentas


def resumen(cuentas, nombres):
    return ", ".join(f"{n}x[{nombres(k)}]" for k, n in sorted(cuentas.items()))


def f_unica(v, d):
    return f"{v:.{d}f}" if v is not None else "N/D"


# listados con los valores de la tabla (para verificar con el libro)
def _items_joback():
    out = []
    for i, (nom, tc, pc, vc, tb, _) in enumerate(JOBACK, 1):
        g = lambda v, f: ("-" if v is None else f % v)
        out.append((i, f"{nom:<26}  tck {g(tc,'%.4f'):>7} pck {g(pc,'%.4f'):>7} "
                       f"vck {g(vc,'%.0f'):>4} tbk {tb:>7.2f}"))
    return out


def _items_cg1():
    out = []
    for i, nom in enumerate(CG_NOM1, 1):
        t, p, v = CG_TC[i - 1], CG_PC[i - 1], CG_VC[i - 1]
        g = lambda x, f: "-" if x == 0 else f % x
        out.append((i, f"{nom:<14}  tc1k {g(t,'%.4f'):>8} pc1k {g(p,'%.6f'):>9} "
                       f"vc1k {g(v,'%.5f'):>8}"))
    return out


def _items_cg2():
    out = []
    for j, nom in enumerate(CG_NOM2, 1):
        t, p, v = CG_TC[77 + j], CG_PC[77 + j], CG_VC[77 + j]
        g = lambda x, f: "-" if x == 0 else f % x
        out.append((j, f"{nom:<30}  tc2j {g(t,'%.4f'):>8} pc2j {g(p,'%.6f'):>9} "
                       f"vc2j {g(v,'%.5f'):>8}"))
    return out


def _items_mp():
    out = []
    for par, nom, tc, pc, vc, tb in MP:
        g = lambda x, f: "*****" if x is None else f % x
        out.append((par, f"{nom:<26}  tcbk {g(tc,'%.4f'):>7} pcbk {g(pc,'%.4f'):>7} "
                         f"vcbk {g(vc,'%.1f'):>6} tbbk {tb:>8.2f}"))
    return out


# ============================================================
#  PRESENTACION
# ============================================================
def imprimir(nombre, filas, exp, notas):
    ancho = 78
    print("\n" + "=" * ancho)
    print(f" SUSTANCIA: {nombre}")
    print("=" * ancho)
    print(f"{'Método':<31}| {'Tc (K)':>8} | {'Pc (bar)':>8} | {'Vc (cm3/mol)':>12} | {'Zc':>6}")
    print("-" * ancho)
    for et, r in filas:
        zc = None
        if r["Tc"] and r["Pc"] and r["Vc"]:
            zc = r["Pc"] * r["Vc"] / (R_CC_BAR * r["Tc"])
        print(f"{et:<31}| {f_unica(r['Tc'],1):>8} | {f_unica(r['Pc'],2):>8} | "
              f"{f_unica(r['Vc'],1):>12} | {f_unica(zc,4):>6}")
    if any(v is not None for v in exp.values()):
        e = exp
        zc = (e["Pc"] * e["Vc"] / (R_CC_BAR * e["Tc"])
              if e["Tc"] and e["Pc"] and e["Vc"] else None)
        print("-" * ancho)
        print(f"{'Experimental':<31}| {f_unica(e['Tc'],1):>8} | {f_unica(e['Pc'],2):>8} | "
              f"{f_unica(e['Vc'],1):>12} | {f_unica(zc,4):>6}")
        print("\n" + " Error relativo respecto al valor experimental (%)")
        print("-" * ancho)
        print(f"{'Método':<31}| {'Tc':>8} | {'Pc':>8} | {'Vc':>12}")
        print("-" * ancho)
        for et, r in filas:
            def er(k):
                if r[k] is None or e[k] is None:
                    return "--"
                return f"{100.0 * (r[k] - e[k]) / e[k]:+.2f}"
            print(f"{et:<31}| {er('Tc'):>8} | {er('Pc'):>8} | {er('Vc'):>12}")
    print("-" * ancho)
    for n in notas:
        print(n)


# ============================================================
#  FLUJO PRINCIPAL
# ============================================================
def calcular_y_mostrar(d):
    Tb = d["Tb"]
    filas, notas = [], []
    jb = None
    natomos, masa = d.get("natomos"), d.get("masa")
    if d["joback"]:
        jb = joback(d["joback"], Tb)
        natomos, masa = jb["natomos"], jb["masa"]
        et = "Joback (Tb exp.)" if Tb else "Joback (Tb est.)"
        filas.append((et, jb))
        notas.append(f"Joback: Tb usada = {jb['Tb_usada']:.2f} K"
                     f"{'' if Tb else ' (estimada: 198 + Σ tbk)'};  N átomos = {natomos};  "
                     f"M = {masa:.3f} g/mol")
    if d["cg1"]:
        filas.append(("Constantinou-Gani 1er orden", constantinou_gani(d["cg1"], {}, 0)))
        if d["cg2"]:
            filas.append(("Constantinou-Gani 2o orden",
                          constantinou_gani(d["cg1"], d["cg2"], 1)))
        else:
            notas.append("C-G: sin grupos de 2o orden (el 2o orden coincide con el 1er orden).")
    if d["mp"]:
        if natomos is None:
            natomos = d.get("natomos") or None
        if natomos is None:
            natomos = int(pedir_num("N° total de átomos de la molécula (incluye H), para Pc de "
                                    "Marrero-Pardillo: ", opcional=False))
        if not Tb and masa is None:
            masa = pedir_num("Masa molar M (g/mol) para estimar Tb con Marrero-Pardillo "
                             "(Enter = usar Tb de Joback): ")
        mpr = marrero_pardillo(d["mp"], natomos, Tb, masa,
                               jb["Tb_est"] if jb else None)
        filas.append((f"Marrero-Pardillo (Tb {mpr['Tb_origen']})", mpr))
        if mpr["Tb_usada"]:
            notas.append(f"Marrero-Pardillo: Tb usada = {mpr['Tb_usada']:.2f} K ({mpr['Tb_origen']});"
                         f"  N átomos = {natomos}")
    if not filas:
        print("No se ingresó ningún método.")
        return
    imprimir(d["nombre"], filas, d["exp"], notas)

    # ========================================================
    # FACTOR ACENTRICO: dos tablas con objetivos distintos
    # Tabla 1: Ambrose-Walton con propiedades estimadas.
    # Tabla 2: Ambrose-Walton con propiedades experimentales y
    #          Constantinou-Gani por contribuciones estructurales.
    # ========================================================
    print("\n FACTOR ACENTRICO (omega)")

    # Tb común para métodos que no estiman Tb por sí mismos (p. ej. C-G):
    # preferir Tb experimental; en su ausencia, usar Tb estimada disponible.
    tb_comun = Tb or (jb.get("Tb_est") if jb else None)
    if tb_comun is None:
        tb_comun = next(
            (r.get("Tb_usada") for _, r in filas if r.get("Tb_usada") is not None),
            None
        )

    print("\n TABLA 1. omega POR AMBROSE-WALTON CON PROPIEDADES ESTIMADAS")
    print("-" * 88)
    print(f"{'Método':<34} | {'Tb usada (K)':>12} | {'Tc (K)':>9} | {'Pc (bar)':>10} | {'omega':>8}")
    print("-" * 88)
    for et, r in filas:
        tb_aw = r.get("Tb_usada") or tb_comun
        om_aw = ambrose_walton(tb_aw, r.get("Tc"), r.get("Pc"))
        print(f"{et:<34} | {f_unica(tb_aw,2):>12} | "
              f"{f_unica(r.get('Tc'),2):>9} | {f_unica(r.get('Pc'),3):>10} | "
              f"{f_unica(om_aw,4):>8}")
    print("-" * 88)
    if Tb is not None:
        print("Tb usada: temperatura de ebullición experimental para todos los métodos.")
    elif tb_comun is not None:
        print("Tb usada: estimada; se emplea la disponible de Joback o Marrero-Pardillo.")
    else:
        print("No se dispone de Tb experimental ni estimada; omega por Ambrose-Walton = N/D.")
    print("N/D indica que falta Tb, Tc o Pc, o que la combinación no permite aplicar la correlación.")

    # La tabla 2 requiere los tres datos experimentales para Ambrose-Walton.
    exp = d.get("exp", {})
    Tb_exp = Tb
    Tc_exp = exp.get("Tc")
    Pc_exp = exp.get("Pc")
    if all(v is not None and v > 0 for v in (Tb_exp, Tc_exp, Pc_exp)):
        om_aw_exp = ambrose_walton(Tb_exp, Tc_exp, Pc_exp)
        om_cg1 = (constantinou_gani_omega(d.get("cg1"), {}, 0)
                  if d.get("cg1") else None)
        om_cg2 = (constantinou_gani_omega(d.get("cg1"), d.get("cg2") or {}, 1)
                  if d.get("cg1") else None)

        print("\n TABLA 2. COMPARACION CON PROPIEDADES EXPERIMENTALES Y CONTRIBUCIONES DE GRUPOS")
        print("-" * 82)
        print(f"{'Método':<47} | {'omega':>10}")
        print("-" * 82)
        print(f"{'Ambrose-Walton (Tb, Tc y Pc experimentales)':<47} | {f_unica(om_aw_exp,4):>10}")
        print(f"{'Constantinou-Gani (1er orden, grupos)':<47} | {f_unica(om_cg1,4):>10}")
        print(f"{'Constantinou-Gani (2o orden, grupos)':<47} | {f_unica(om_cg2,4):>10}")
        print("-" * 82)
        print("C-G calcula omega directamente a partir de las contribuciones estructurales w1k y w2j.")
        print("N/D indica que falta alguna contribución tabulada para uno de los grupos seleccionados.")
    else:
        print("\n TABLA 2 omitida: se requieren Tb, Tc y Pc experimentales.")

    aviso = [et for et, r in filas if None in (r["Tc"], r["Pc"], r["Vc"])]
    if aviso:
        print("N/D = sin dato: algún grupo usado no tiene contribución tabulada para esa propiedad.")
    print("Zc = Pc·Vc/(R·Tc), R = 83.1446 cm3·bar/(mol·K).")


def ingresar_sustancia():
    d = {"nombre": input("\nNombre de la sustancia (opcional): ").strip() or "(sin nombre)"}
    d["Tb"] = pedir_num("Tb experimental [K] (Enter = estimar con cada método): ")
    d["joback"] = leer_grupos(
        "MÉTODO DE JOBACK (41 grupos)", _items_joback(),
        "tck/pck/vck/tbk: contribuciones de la Tabla C-1 (compárelas con su libro)")
    d["cg1"] = leer_grupos(
        "CONSTANTINOU-GANI: GRUPOS DE PRIMER ORDEN (78 grupos)", _items_cg1(),
        "tc1k/pc1k/vc1k: contribuciones de la Tabla C-2 (compárelas con su libro)")
    d["cg2"] = None
    if d["cg1"]:
        d["cg2"] = leer_grupos(
            "CONSTANTINOU-GANI: GRUPOS DE SEGUNDO ORDEN (43 grupos; Enter/n = ninguno)",
            _items_cg2(), "tc2j/pc2j/vc2j: contribuciones de la Tabla C-3")
    d["mp"] = leer_grupos(
        "MARRERO-PARDILLO (167 pares de grupos, Tabla 2-5)", _items_mp(),
        "pares de átomos/grupos enlazados; use el N° de par de la Tabla 2-5")
    print("\nValores experimentales para comparar (Enter para omitir):")
    d["exp"] = {"Tc": pedir_num("  Tc [K]: "), "Pc": pedir_num("  Pc [bar]: "),
                "Vc": pedir_num("  Vc [cm3/mol]: ")}
    return d


def ejemplo_libro():
    print("\nEjemplo 2-1/2-2/2-6 del libro: 2-etilfenol (Tb exp. = 477.67 K)")
    return {"nombre": "2-etilfenol (ejemplo del libro)", "Tb": 477.67,
            "joback": {1: 1, 2: 1, 14: 4, 15: 2, 21: 1},
            "cg1": {1: 1, 11: 4, 14: 1, 17: 1}, "cg2": None,
            "mp": {2: 1, 37: 1, 130: 1, 131: 2, 133: 2, 141: 1, 149: 1},
            "exp": {"Tc": 703.0, "Pc": 43.0, "Vc": None}}


def main():
    print("=" * 74)
    print("  PROPIEDADES CRÍTICAS Y FACTOR ACÉNTRICO  (Tc, Pc, Vc, omega)")
    print("  Joback  |  Constantinou-Gani  |  Marrero-Pardillo")
    print("=" * 74)
    while True:
        print("\n  1 = Nueva sustancia")
        print("  2 = Ejemplo del libro (2-etilfenol) para verificar el programa")
        print("  3 = Salir")
        op = input("Opción: ").strip()
        if op == "3":
            print("Fin.")
            break
        if op == "2":
            d = ejemplo_libro()
        elif op == "1":
            d = ingresar_sustancia()
        else:
            continue
        try:
            calcular_y_mostrar(d)
        except Exception as e:
            print(f"  Error de cálculo: {e}")


if __name__ == "__main__":
    main()
