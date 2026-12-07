#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 15:21:10 2026

@author: amaury, juliette
"""
#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
import os
from PIL import Image
import tifffile
import tkinter as tk
N = 9
# the plate turns CLOCKWISE (x -> -y) when its scale goes 0, 40, ... 320 deg, fast axis along x at 0 (Amaury,
# 2026-11-03): physical angle = PLATE_SENSE x scale. With +1 (the former convention) alpha and epsilon came out
# with the wrong sign (S2, S3 flipped; S1 and the degree of polarisation were right)
PLATE_SENSE = -1
omega = PLATE_SENSE*np.linspace(0, 2*np.pi, N+1)[:-1]

def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)],
                     [np.sin(angle), np.cos(angle)]])
    
def rotation_elt_opt(element, omega):
    rot1 = rotation(omega)
    rot2 = rotation(-omega)
    return rot1@element@rot2
look_up_folder = '/mnt/d/Amaury/DATA/'
polars = [0,40,80,120,160,200,240,280,320]
path_raw = ['/mnt/d/Amaury/DATA/2026_07_17_calibr_polar_analyser/nopolar/'+str(i)+'/images/RAW_DATA/image_Pos0.ome.tif' for i in polars]
path_raw2 = ['/mnt/d/Amaury/DATA/2026_08_24_calibr_polar_final_without_polarizer/45/'+str(i)+'/images/RAW_DATA/image_Pos0.ome.tif' for i in polars]
#path_raw2 = ['/mnt/d/Amaury/DATA/2026_07_20_calibr_polar_analyser_before_wollaston/45/'+str(i)+'/images/RAW_DATA/image_Pos0.ome.tif' for i in polars]

#%%
raw = []
raw2 = []
for i, pol in enumerate(polars):
    with tifffile.TiffFile(path_raw[i]) as tif:
             raw.append(np.mean(tif.asarray(), axis=0))
for i, pol in enumerate(polars):
    with tifffile.TiffFile(path_raw2[i]) as tif:
             raw2.append(np.mean(tif.asarray(), axis=0))
raw2 = np.array(raw2)
raw = np.array(raw)
#%%

carre1 = [[20,100],[100,180]]
carre2 = [[20,320],[100,390]]
carre3 = [[220,100],[310,180]]
carre4 = [[220,320],[310,390]]
carre5 = [[420,100],[500,180]]
carre6 = [[420,320],[500,390]]

carreA = [[30,310],[40,330]]
carreB = [[200,280],[250,340]]
carreC = [[450,290],[500,340]]
#%%
I1 = np.mean(raw[:,carre1[0][1]:carre1[1][1],carre1[0][0]:carre1[1][0]], axis=(1,2))
I2 = np.mean(raw[:,carre2[0][1]:carre2[1][1],carre2[0][0]:carre2[1][0]], axis=(1,2))
I3 = np.mean(raw[:,carre3[0][1]:carre3[1][1],carre3[0][0]:carre3[1][0]], axis=(1,2))
I4 = np.mean(raw[:,carre4[0][1]:carre4[1][1],carre4[0][0]:carre4[1][0]], axis=(1,2))
I5 = np.mean(raw[:,carre5[0][1]:carre5[1][1],carre5[0][0]:carre5[1][0]], axis=(1,2))
I6 = np.mean(raw[:,carre6[0][1]:carre6[1][1],carre6[0][0]:carre6[1][0]], axis=(1,2))
Iback1 = np.mean(raw[0,0:200,50:150])

Iback = np.mean(raw2[0,0:200,0:200])
IA = np.mean(raw2[:,carreA[0][1]:carreA[1][1],carreA[0][0]:carreA[1][0]], axis=(1,2))-Iback
IB = np.mean(raw2[:,carreB[0][1]:carreB[1][1],carreB[0][0]:carreB[1][0]], axis=(1,2))-Iback
IC = np.mean(raw2[:,carreC[0][1]:carreC[1][1],carreC[0][0]:carreC[1][0]], axis=(1,2))-Iback

# %% Calcul de phi

#données constructeur
# OLD quarter-wave plate of the analyser (used up to 2026-12)
lbda_list_old = list(range(400, 801))
phi_list_old = [
0.19896, 0.19991, 0.20086, 0.20180, 0.20274, 0.20368, 0.20461, 0.20553,
0.20645, 0.20737, 0.20828, 0.20919, 0.21009, 0.21099, 0.21188, 0.21277,
0.21365, 0.21452, 0.21539, 0.21625, 0.21711, 0.21796, 0.21880, 0.21964,
0.22047, 0.22130, 0.22212, 0.22293, 0.22373, 0.22453, 0.22532, 0.22610,
0.22688, 0.22765, 0.22841, 0.22917, 0.22992, 0.23066, 0.23140, 0.23213,
0.23285, 0.23356, 0.23427, 0.23496, 0.23566, 0.23634, 0.23702, 0.23769,
0.23835, 0.23901, 0.23965, 0.24029, 0.24093, 0.24155, 0.24217, 0.24278,
0.24339, 0.24399, 0.24458, 0.24516, 0.24574, 0.24630, 0.24687, 0.24742,
0.24797, 0.24851, 0.24904, 0.24957, 0.25009, 0.25060, 0.25111, 0.25161,
0.25210, 0.25258, 0.25306, 0.25353, 0.25400, 0.25446, 0.25491, 0.25535,
0.25579, 0.25623, 0.25665, 0.25707, 0.25748, 0.25789, 0.25829, 0.25868,
0.25907, 0.25945, 0.25983, 0.26020, 0.26056, 0.26092, 0.26127, 0.26162,
0.26195, 0.26229, 0.26262, 0.26294, 0.26325, 0.26357, 0.26387, 0.26417,
0.26446, 0.26475, 0.26504, 0.26531, 0.26559, 0.26585, 0.26611, 0.26637,
0.26662, 0.26687, 0.26711, 0.26735, 0.26758, 0.26780, 0.26802, 0.26824,
0.26845, 0.26866, 0.26886, 0.26906, 0.26925, 0.26944, 0.26962, 0.26980,
0.26998, 0.27015, 0.27031, 0.27047, 0.27063, 0.27078, 0.27093, 0.27107,
0.27121, 0.27135, 0.27148, 0.27161, 0.27174, 0.27186, 0.27197, 0.27208,
0.27219, 0.27230, 0.27240, 0.27249, 0.27259, 0.27268, 0.27276, 0.27285,
0.27293, 0.27300, 0.27308, 0.27314, 0.27321, 0.27327, 0.27333, 0.27339,
0.27344, 0.27349, 0.27353, 0.27358, 0.27362, 0.27365, 0.27369, 0.27372,
0.27375, 0.27377, 0.27379, 0.27381, 0.27383, 0.27384, 0.27385, 0.27386,
0.27387, 0.27387, 0.27387, 0.27387, 0.27386, 0.27386, 0.27385, 0.27383,
0.27382, 0.27380, 0.27378, 0.27376, 0.27373, 0.27371, 0.27368, 0.27365,
0.27361, 0.27358, 0.27354, 0.27350, 0.27346, 0.27341, 0.27337, 0.27332,
0.27327, 0.27321, 0.27316, 0.27310, 0.27305, 0.27298, 0.27292, 0.27286,
0.27279, 0.27272, 0.27266, 0.27258, 0.27251, 0.27244, 0.27236, 0.27228,
0.27220, 0.27212, 0.27204, 0.27195, 0.27187, 0.27178, 0.27169, 0.27160,
0.27151, 0.27141, 0.27132, 0.27122, 0.27112, 0.27102, 0.27092, 0.27082,
0.27072, 0.27061, 0.27051, 0.27040, 0.27029, 0.27018, 0.27007, 0.26996,
0.26985, 0.26973, 0.26962, 0.26950, 0.26938, 0.26926, 0.26914, 0.26902,
0.26890, 0.26877, 0.26865, 0.26852, 0.26840, 0.26827, 0.26814, 0.26801,
0.26788, 0.26775, 0.26762, 0.26749, 0.26735, 0.26722, 0.26708, 0.26695,
0.26681, 0.26667, 0.26653, 0.26639, 0.26625, 0.26611, 0.26597, 0.26582,
0.26568, 0.26554, 0.26539, 0.26525, 0.26510, 0.26495, 0.26481, 0.26466,
0.26451, 0.26436, 0.26421, 0.26406, 0.26391, 0.26375, 0.26360, 0.26345,
0.26329, 0.26314, 0.26299, 0.26283, 0.26267, 0.26252, 0.26236, 0.26220,
0.26205, 0.26189, 0.26173, 0.26157, 0.26141, 0.26125, 0.26109, 0.26093,
0.26077, 0.26061, 0.26045, 0.26028, 0.26012, 0.25996, 0.25979, 0.25963,
0.25947, 0.25930, 0.25914, 0.25897, 0.25881, 0.25864, 0.25847, 0.25831,
0.25814, 0.25797, 0.25781, 0.25764, 0.25747, 0.25731, 0.25714, 0.25697,
0.25680, 0.25663, 0.25646, 0.25629, 0.25612, 0.25595, 0.25578, 0.25561,
0.25544, 0.25527, 0.25510, 0.25493, 0.25476, 0.25459, 0.25442, 0.25425,
0.25408, 0.25391, 0.25373, 0.25356, 0.25339, 0.25322, 0.25305, 0.25288,
0.25270, 0.25253, 0.25236, 0.25219, 0.25201, 0.25184, 0.25167, 0.25150,
0.25132, 0.25115, 0.25098, 0.25080, 0.25063, 0.25046, 0.25029, 0.25011,
0.24994, 0.24977, 0.24959, 0.24942, 0.24925, 0.24907, 0.24890, 0.24873,
0.24856, 0.24838, 0.24821, 0.24804, 0.24786, 0.24769, 0.24752, 0.24734,
0.24717, 0.24700, 0.24683, 0.24665, 0.24648, 0.24631, 0.24614, 0.24596,
0.24579, 0.24562, 0.24545, 0.24527, 0.24510, 0.24493, 0.24476, 0.24459,
0.24441
] #en unité de lambda

# NEW quarter-wave plate of the analyser (2026-12-07): Thorlabs AQWP05M-580, achromatic 350-850 nm, theoretical
# retardance of the Thorlabs data file aqwpxxm-580_data.xlsx (sheet Retardance, column Achromat; typical values,
# lot-to-lot variations possible), 300-1000 nm every 1 nm, in waves
lbda_list_new = list(range(300, 1001))
phi_list_new = [
0.2362171, 0.2375026, 0.2387324, 0.2399084, 0.2410327, 0.2421073, 0.2431341, 0.2441148,
0.2450511, 0.2459448, 0.2467974, 0.2476104, 0.2483853, 0.2491236, 0.2498266, 0.2504957,
0.2511320, 0.2517368, 0.2523112, 0.2528565, 0.2533736, 0.2538637, 0.2543277, 0.2547665,
0.2551812, 0.2555726, 0.2559416, 0.2562890, 0.2566156, 0.2569222, 0.2572095, 0.2574783,
0.2577292, 0.2579629, 0.2581801, 0.2583813, 0.2585672, 0.2587384, 0.2588953, 0.2590386,
0.2591687, 0.2592862, 0.2593915, 0.2594851, 0.2595675, 0.2596390, 0.2597001, 0.2597512,
0.2597927, 0.2598250, 0.2598483, 0.2598631, 0.2598698, 0.2598685, 0.2598597, 0.2598437,
0.2598207, 0.2597910, 0.2597549, 0.2597126, 0.2596645, 0.2596107, 0.2595516, 0.2594872,
0.2594179, 0.2593439, 0.2592653, 0.2591825, 0.2590954, 0.2590044, 0.2589097, 0.2588113,
0.2587096, 0.2586045, 0.2584964, 0.2583852, 0.2582713, 0.2581547, 0.2580356, 0.2579141,
0.2577903, 0.2576643, 0.2575363, 0.2574065, 0.2572748, 0.2571414, 0.2570064, 0.2568699,
0.2567320, 0.2565929, 0.2564525, 0.2563110, 0.2561684, 0.2560250, 0.2558806, 0.2557354,
0.2555895, 0.2554429, 0.2552958, 0.2551481, 0.2550000, 0.2548515, 0.2547026, 0.2545535,
0.2544041, 0.2542546, 0.2541050, 0.2539552, 0.2538055, 0.2536558, 0.2535062, 0.2533567,
0.2532073, 0.2530581, 0.2529092, 0.2527606, 0.2526122, 0.2524642, 0.2523166, 0.2521694,
0.2520226, 0.2518764, 0.2517306, 0.2515853, 0.2514406, 0.2512965, 0.2511530, 0.2510101,
0.2508679, 0.2507263, 0.2505854, 0.2504453, 0.2503059, 0.2501672, 0.2500294, 0.2498923,
0.2497560, 0.2496205, 0.2494859, 0.2493521, 0.2492192, 0.2490872, 0.2489561, 0.2488259,
0.2486965, 0.2485682, 0.2484407, 0.2483142, 0.2481887, 0.2480641, 0.2479405, 0.2478179,
0.2476963, 0.2475757, 0.2474560, 0.2473374, 0.2472198, 0.2471033, 0.2469877, 0.2468733,
0.2467598, 0.2466474, 0.2465360, 0.2464257, 0.2463165, 0.2462083, 0.2461011, 0.2459951,
0.2458901, 0.2457861, 0.2456833, 0.2455815, 0.2454808, 0.2453812, 0.2452826, 0.2451852,
0.2450888, 0.2449935, 0.2448993, 0.2448061, 0.2447141, 0.2446231, 0.2445332, 0.2444444,
0.2443567, 0.2442700, 0.2441845, 0.2441000, 0.2440166, 0.2439342, 0.2438530, 0.2437728,
0.2436937, 0.2436157, 0.2435387, 0.2434628, 0.2433880, 0.2433142, 0.2432415, 0.2431698,
0.2430992, 0.2430297, 0.2429612, 0.2428938, 0.2428274, 0.2427621, 0.2426978, 0.2426345,
0.2425723, 0.2425111, 0.2424509, 0.2423918, 0.2423337, 0.2422766, 0.2422206, 0.2421655,
0.2421115, 0.2420585, 0.2420064, 0.2419554, 0.2419054, 0.2418564, 0.2418083, 0.2417613,
0.2417153, 0.2416702, 0.2416261, 0.2415830, 0.2415408, 0.2414996, 0.2414594, 0.2414202,
0.2413819, 0.2413445, 0.2413081, 0.2412727, 0.2412382, 0.2412046, 0.2411720, 0.2411403,
0.2411095, 0.2410796, 0.2410507, 0.2410227, 0.2409956, 0.2409694, 0.2409441, 0.2409197,
0.2408962, 0.2408736, 0.2408519, 0.2408311, 0.2408111, 0.2407921, 0.2407739, 0.2407565,
0.2407401, 0.2407245, 0.2407098, 0.2406959, 0.2406829, 0.2406707, 0.2406593, 0.2406488,
0.2406392, 0.2406304, 0.2406224, 0.2406152, 0.2406088, 0.2406033, 0.2405986, 0.2405947,
0.2405916, 0.2405893, 0.2405878, 0.2405871, 0.2405871, 0.2405880, 0.2405897, 0.2405921,
0.2405953, 0.2405993, 0.2406041, 0.2406096, 0.2406159, 0.2406229, 0.2406307, 0.2406393,
0.2406486, 0.2406586, 0.2406694, 0.2406810, 0.2406932, 0.2407062, 0.2407199, 0.2407344,
0.2407495, 0.2407654, 0.2407820, 0.2407993, 0.2408173, 0.2408361, 0.2408555, 0.2408756,
0.2408964, 0.2409179, 0.2409401, 0.2409630, 0.2409865, 0.2410107, 0.2410356, 0.2410612,
0.2410875, 0.2411144, 0.2411419, 0.2411702, 0.2411990, 0.2412286, 0.2412587, 0.2412896,
0.2413210, 0.2413532, 0.2413859, 0.2414193, 0.2414533, 0.2414879, 0.2415232, 0.2415591,
0.2415956, 0.2416327, 0.2416704, 0.2417087, 0.2417477, 0.2417872, 0.2418274, 0.2418681,
0.2419095, 0.2419514, 0.2419939, 0.2420370, 0.2420807, 0.2421250, 0.2421699, 0.2422153,
0.2422613, 0.2423079, 0.2423550, 0.2424027, 0.2424510, 0.2424998, 0.2425492, 0.2425991,
0.2426496, 0.2427006, 0.2427522, 0.2428043, 0.2428570, 0.2429102, 0.2429639, 0.2430182,
0.2430730, 0.2431283, 0.2431842, 0.2432406, 0.2432975, 0.2433549, 0.2434128, 0.2434713,
0.2435302, 0.2435897, 0.2436497, 0.2437102, 0.2437711, 0.2438326, 0.2438946, 0.2439571,
0.2440200, 0.2440835, 0.2441474, 0.2442118, 0.2442767, 0.2443421, 0.2444080, 0.2444743,
0.2445411, 0.2446084, 0.2446762, 0.2447444, 0.2448131, 0.2448822, 0.2449519, 0.2450219,
0.2450925, 0.2451634, 0.2452349, 0.2453068, 0.2453791, 0.2454519, 0.2455251, 0.2455988,
0.2456729, 0.2457474, 0.2458224, 0.2458978, 0.2459737, 0.2460499, 0.2461266, 0.2462038,
0.2462813, 0.2463593, 0.2464377, 0.2465165, 0.2465957, 0.2466754, 0.2467555, 0.2468359,
0.2469168, 0.2469981, 0.2470798, 0.2471619, 0.2472444, 0.2473273, 0.2474106, 0.2474942,
0.2475783, 0.2476628, 0.2477477, 0.2478329, 0.2479186, 0.2480046, 0.2480910, 0.2481778,
0.2482650, 0.2483525, 0.2484405, 0.2485288, 0.2486175, 0.2487065, 0.2487959, 0.2488857,
0.2489759, 0.2490664, 0.2491573, 0.2492485, 0.2493402, 0.2494321, 0.2495244, 0.2496171,
0.2497102, 0.2498036, 0.2498973, 0.2499914, 0.2500858, 0.2501806, 0.2502757, 0.2503712,
0.2504670, 0.2505632, 0.2506597, 0.2507565, 0.2508537, 0.2509512, 0.2510490, 0.2511472,
0.2512457, 0.2513445, 0.2514437, 0.2515431, 0.2516429, 0.2517431, 0.2518435, 0.2519443,
0.2520454, 0.2521468, 0.2522485, 0.2523505, 0.2524529, 0.2525556, 0.2526585, 0.2527618,
0.2528654, 0.2529693, 0.2530735, 0.2531780, 0.2532828, 0.2533879, 0.2534934, 0.2535991,
0.2537051, 0.2538114, 0.2539180, 0.2540249, 0.2541321, 0.2542396, 0.2543473, 0.2544554,
0.2545637, 0.2546724, 0.2547813, 0.2548905, 0.2550000, 0.2551098, 0.2552198, 0.2553302,
0.2554408, 0.2555516, 0.2556628, 0.2557743, 0.2558860, 0.2559979, 0.2561102, 0.2562227,
0.2563355, 0.2564486, 0.2565619, 0.2566755, 0.2567894, 0.2569035, 0.2570179, 0.2571325,
0.2572475, 0.2573626, 0.2574781, 0.2575937, 0.2577097, 0.2578259, 0.2579423, 0.2580590,
0.2581760, 0.2582932, 0.2584107, 0.2585284, 0.2586463, 0.2587645, 0.2588830, 0.2590017,
0.2591206, 0.2592398, 0.2593592, 0.2594789, 0.2595988, 0.2597189, 0.2598393, 0.2599599,
0.2600808, 0.2602019, 0.2603232, 0.2604447, 0.2605665, 0.2606886, 0.2608108, 0.2609333,
0.2610560, 0.2611789, 0.2613021, 0.2614255, 0.2615491, 0.2616730, 0.2617970, 0.2619213,
0.2620458, 0.2621705, 0.2622955, 0.2624207, 0.2625460, 0.2626717, 0.2627975, 0.2629235,
0.2630498, 0.2631762, 0.2633029, 0.2634298, 0.2635569, 0.2636842, 0.2638117, 0.2639395,
0.2640674, 0.2641955, 0.2643239, 0.2644525, 0.2645812, 0.2647102, 0.2648394, 0.2649687,
0.2650983, 0.2652281, 0.2653581, 0.2654882, 0.2656186, 0.2657492, 0.2658799, 0.2660109,
0.2661421, 0.2662734, 0.2664050, 0.2665367, 0.2666686, 0.2668008, 0.2669331, 0.2670656,
0.2671983, 0.2673312, 0.2674643, 0.2675975, 0.2677310, 0.2678646, 0.2679984, 0.2681324,
0.2682666, 0.2684010, 0.2685355, 0.2686703, 0.2688052, 0.2689403, 0.2690756, 0.2692110,
0.2693467, 0.2694825, 0.2696185, 0.2697546, 0.2698910, 0.2700275, 0.2701642, 0.2703011,
0.2704381, 0.2705753, 0.2707127, 0.2708502, 0.2709880, 0.2711259, 0.2712639, 0.2714022,
0.2715406, 0.2716791, 0.2718179, 0.2719568, 0.2720958, 0.2722351, 0.2723745, 0.2725140,
0.2726537, 0.2727936, 0.2729337, 0.2730739, 0.2732143, 0.2733548, 0.2734955, 0.2736363,
0.2737773, 0.2739185, 0.2740598, 0.2742013, 0.2743429, 0.2744847, 0.2746267, 0.2747687,
0.2749110, 0.2750534, 0.2751960, 0.2753387, 0.2754815, 0.2756245, 0.2757677, 0.2759110,
0.2760545, 0.2761981, 0.2763419, 0.2764858, 0.2766298, 0.2767740, 0.2769184, 0.2770628,
0.2772075, 0.2773523, 0.2774972, 0.2776423, 0.2777875, 0.2779328, 0.2780783, 0.2782240,
0.2783697, 0.2785157, 0.2786617, 0.2788079, 0.2789542, 0.2791007, 0.2792473, 0.2793941,
0.2795410, 0.2796880, 0.2798352, 0.2799825, 0.2801299, 0.2802774, 0.2804251, 0.2805730,
0.2807209, 0.2808690, 0.2810173, 0.2811656, 0.2813141
] #en unité de lambda

# True: new plate (AQWP05M-580), False: old plate (table above)
new_waveplate = False
lbda_list, phi_list = (lbda_list_new, phi_list_new) if new_waveplate else (lbda_list_old, phi_list_old)

#%% functions
#dephasage lame d'onde
lbda = 620 #arrondi à l'unité
phi_val = phi_list[lbda_list.index(lbda)]*2*np.pi
def polar_analysis(I_, plot=False, verif_fit=False, offset=None):
    '''
    polarisation (alpha, epsilon) of the light from the intensities I_ after a rotating quarter wave plate (angles
    omega, retardance phi_val) and a fixed polarizer. offset (rad): angle of the plate zero relative to the
    polarizer; None: estimated from the 2 omega terms (see below), which needs elliptical light (S3 != 0): for nearly
    linear light, measure it once with elliptical or circular light and give it here
    '''
    P2 = np.ones(N)
    P4 = np.ones(N)
    Q2 = np.ones(N)
    Q4 = np.ones(N)
    for p in range(N):
        P2[p] = I_[p]*np.cos(2*omega[p])
        P4[p] = I_[p]*np.cos(4*omega[p])
        Q2[p] = I_[p]*np.sin(2*omega[p])
        Q4[p] = I_[p]*np.sin(4*omega[p])
    p_0 = (1/N)*sum(I_)
    p_2 = (2/N)*sum(P2)
    q_2  = (2/N)*sum(Q2)
    q_4 = (2/N)*sum(Q4)
    p_4 = (2/N)*sum(P4)

    #-------correction décalage lame/polariseur
    # an offset of the plate turns the sin(2 omega) term (S3) into cos(2 omega): p_2 = q_2 tan(2 offset).
    # arctan (in ]-45, 45[ deg) and not arctan2: with arctan2 the offset came out at ~ +-90 deg when q_2 < 0, which
    # turned omega by 90 deg, flipped sin(2 omega) and forced q_2 > 0: the handedness (sign of epsilon) was lost
    print(f'P2 = {p_2}')
    print(f'Q2 = {q_2}')
    if offset is None:
        decalage_pola = 0.5*np.arctan(p_2/q_2) if q_2 != 0 else 0.
    else:
        decalage_pola = offset
    #decalage_pola = np.radians(-6)
    #print('first measurements had a 90 error on the axis of the quarter')
    #decalage_pola-=np.pi/2 # first measurements had a 90 error on the axis of the quarter
    print(f'decalage du polariseur : {np.degrees(decalage_pola):.2f}')

    omega_corr = omega + decalage_pola
    #calcul des coefs de Fourier expérimentaux
    P2 = np.ones(N)
    P4 = np.ones(N)
    Q2 = np.ones(N)
    Q4 = np.ones(N)
    for p in range(N):
        P2[p] = I_[p]*np.cos(2*omega_corr[p])
        P4[p] = I_[p]*np.cos(4*omega_corr[p])
        Q2[p] = I_[p]*np.sin(2*omega_corr[p])
        Q4[p] = I_[p]*np.sin(4*omega_corr[p])
    p_0 = (1/N)*sum(I_)
    p_2  = (2/N)*sum(P2)
    q_2  = (2/N)*sum(Q2)
    q_4 = (2/N)*sum(Q4)
    p_4 = (2/N)*sum(P4)

    print(f'P2" = {p_2}')
    print(f'Q2" = {q_2}')
    print(f'P4" = {p_4}')
    print(f'Q4" = {q_4}')

    #--------------dépolarisation
    #paramètres de stokes
    # with the polarizer along y, plate = diag(1, exp(i phi)) rotated by omega, E = rot(alpha) (cos eps, i sin eps):
    # q_2 = -S3 sin(phi) (checked by simulation: alpha, eps of both signs and the offset are found back). With the
    # polarizer along x the sign of S3 changes: check once with light of known handedness
    S3 = -q_2 / np.sin(phi_val)
    S1 = 2*p_4 / (np.cos(phi_val)-1)
    S2 = 2*q_4 / (np.cos(phi_val)-1)
    S0 = p_0 + S1*(1 + np.cos(phi_val))/2

    q = S1/S0
    u = S2/S0
    v = S3/S0

    depola = np.sqrt(q**2+u**2+v**2)

    alpha = 0.5*np.arctan2(S2, S1)
    epsilon = 0.5*np.arctan2(S3, np.sqrt(S1**2 + S2**2))
    #alpha = 0.5*np.arctan2(-q_4,-p_4)
    #epsilon = 0.5*np.arctan2(-(q_2*np.sin(2*alpha)*(np.cos(phi_val)-1)),-(2*q_4*np.sin(phi_val)))
    
    #print(f"On obtient α = {alpha*180/np.pi} et ε = {epsilon*180/np.pi}")
    if plot:
        # demi-axes de l'ellipse
        a = np.cos(epsilon)
        b = np.sin(epsilon)
        
        # Tracé paramétrique 
        t = np.linspace(0, 2 * np.pi, 500)
        x = a * np.cos(t) * np.cos(alpha) - b * np.sin(t) * np.sin(alpha)
        y = a * np.cos(t) * np.sin(alpha) + b * np.sin(t) * np.cos(alpha)
        X = np.linspace(-1, 1, 500)
        
        plt.figure(figsize=(5, 5))
        plt.plot(x, y)
        if abs(epsilon)>1e-16:
            if epsilon<0:# position de la flèche sur la courbe
                i = 400
            if epsilon>=0:
                i = 100  # position de la flèche sur la courbe
            dx = x[i+1] - x[i]
            dy = y[i+1] - y[i]
            plt.annotate('', xy=(x[i]+dx, y[i]+dy), xytext=(x[i], y[i]),
                         arrowprops=dict(arrowstyle='->', color='red', lw=2))
            plt.plot(X*np.cos(alpha), np.sin(alpha)*X)
            plt.plot(X*np.cos(alpha-np.pi/2), np.sin(alpha-np.pi/2)*X)
            plt.axhline(0, color='gray', linewidth=0.5)
            plt.axvline(0, color='gray', linewidth=0.5)
            plt.axis('equal')
            plt.grid(True, alpha=0.3)
            plt.title(f'Ellipse de polarisation  α={alpha*180/np.pi}°, ε={epsilon*180/np.pi}°, depola={depola}')
            plt.xlabel('Ex')
            plt.ylabel('Ey')
            plt.tight_layout()
            plt.show()
    if verif_fit:
        N_ = 1000
        omega__ = PLATE_SENSE*np.linspace(0, 2*np.pi, N_+1)[:-1] + decalage_pola
        omega_exp = omega + decalage_pola
        # "mesures" d'intensité en sortie du montage

        I__ = np.ones(N_)
        '''
        for p in range (N_):
            E = polariseur_y@rotation_elt_opt(quart_onde,omega[p])@pola_inc
            I[p] = abs(E[1,0])**2
        '''

        for p in range(N_):
            I__[p] = p_0 + p_4*np.cos(4*omega__[p]) + q_2*np.sin(2*omega__[p])+ p_2*np.cos(2*omega__[p])+q_4*np.sin(4*omega__[p])

        plt.plot(omega__, I__)
        plt.scatter(omega_exp,I_)
        plt.xlabel('omega')
        plt.ylabel('I(omega)')
        plt.show()
    phi = np.arctan2(np.sin(2*epsilon), np.cos(2*epsilon)*np.sin(2*alpha))
    Ex = np.sqrt(0.5*(1+np.cos(2*epsilon)*np.cos(2*alpha)))
    Ey = np.sqrt(0.5*(1-np.cos(2*epsilon)*np.cos(2*alpha)))
    return epsilon, alpha, Ex, Ey, phi

#%%

epsilon, alpha, Ex, Ey, phi = polar_analysis(IB, plot=True, verif_fit=True)
print(f'epsilon" = {epsilon*180/np.pi}')
print(f'alpha" = {alpha*180/np.pi}')
print(f'Ex" = {Ex}')
print(f'Ey" = {Ey}')
print(f'phi" = {phi}')

#%%
''' 
A = 0.8
B = 0.62
C = 0.59
D = 0.79
phiC = -0.23
phiDB = 2.98

A =  0.8668759124839902 # best version
B = 0.5870852690046182
C = 0.4985239737014151
D = 0.8095250996218555
phiC = 0.2889154491430255
phiDB = -2.9532601513428656
''' 
A =  0.8909791204551392
B = 0.505643433201802
C = 0.4540442785819315
D = 0.8627425563051209
phiC = -0.32460758222046554
phiDB = 2.8342197809269853


phiB = np.linspace(0,2*np.pi, 100)
func = phiC+np.arctan2((D*np.sin(phiDB+phiB-phiC)),(C+D*np.cos(phiDB+phiB-phiC)))-np.arctan2((B*np.sin(phiB)),(A+B*np.cos(phiB)))
plt.plot(phiB, func)
#plt.axhline(1.1)
#plt.axvline(3.82)
plt.axhline(1.009256885667573)
plt.axvline(4.195)
plt.grid()
plt.show()
phiB = 4.195
phiD = phiDB+phiB
#%%
J1 = rotation(0*np.pi/180)@np.array([[A, B*np.exp(1j*phiB)],[C*np.exp(1j*phiC), D*np.exp(1j*phiD)]])
phia = np.angle(J1[0,0])
J1 = np.exp(-1j*phia)*J1
print(J1)
print(np.abs(J1[0,0])**2+np.abs(J1[1,0])**2)
print(np.abs(J1[0,1])**2+np.abs(J1[1,1])**2)
#%%
'''
A = 0.38
B = 0.93
C = 0.92
D = 0.36
phiC = 2.49
phiDB = -0.55 
A =  0.3156127707159146
B = 0.9591632828542673
C = 0.9488880750441664
D = 0.2828529597232894
phiC = -2.330143009967272
phiDB = 0.7466871004606931
'''
A =  0.3167651506500153
B = 0.9358510462414047
C = 0.9485040006946059
D = 0.3523958275134203
phiC = 2.2338342800407056
phiDB = -0.801892200962413

phiB = np.linspace(0,2*np.pi, 100)
func = phiC+np.arctan2((D*np.sin(phiDB+phiB-phiC)),(C+D*np.cos(phiDB+phiB-phiC)))-np.arctan2((B*np.sin(phiB)),(A+B*np.cos(phiB)))
plt.plot(phiB, func)
plt.axhline(-0.9716145618923928+2*np.pi)
plt.axvline(3.22)
plt.grid()
plt.show()
phiB = 3.22
phiD = phiDB+phiB

#%%
J2 = rotation(0*np.pi/180)@np.array([[A, B*np.exp(1j*phiB)],[C*np.exp(1j*phiC), D*np.exp(1j*phiD)]])
phia = np.angle(J2[0,0])
J2 = np.exp(-1j*phia)*J2
print(J2)
print(np.abs(J2[0,0])**2+np.abs(J2[1,0])**2)
print(np.abs(J2[0,1])**2+np.abs(J2[1,1])**2)
#%%
'''
# version -6
J1 = np.array(
    [[ 0.73570412-4.66978868e-20j ,-0.55993755-4.17129978e-01j],
     [ 0.65226294-1.46261776e-01j , 0.63913023+3.35387942e-01j]]
)

J2 = np.array([[ 0.30704435-1.92859416e-18j ,-0.95271127-9.24685391e-02j],
 [-0.64786141+6.90506597e-01j ,-0.22848831+1.61505073e-01j]]
)

#version 6
J1 = np.array(
    [[ 0.85578077-3.21326405e-19j ,-0.40253629-3.52810255e-01j],
 [ 0.48982534-1.25739435e-01j , 0.72637384+4.40874695e-01j]]
)

J2 = np.array([[ 0.45810932-7.52974492e-19j, -0.80096897-3.94932188e-01j],
 [-0.7528251 +4.62806894e-01j, -0.44382108-3.54001770e-04j]]
)
''' 
J1_fit = np.array([[ 0.77294344        ,             -0.37847298 + 1j*  -0.5097466 ],[
      -0.24436265 + 1j*  0.58565116  ,   -0.7503899 + 1j*  0.18626373 ]])
J2_fit = np.array([[ 0.22273345               ,      -0.8014731 + 1j*  -0.55417156 ],[
      0.48960716 + 1j*  0.84284395   ,  -0.017539864 + 1j*  0.2226117 ]])

#%%
for u in np.linspace(90, 180, 9):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    for ax, (J, label) in zip(axes, [(J1, 'J1'), (J1_fit, 'J1_fit')]):
        value = J @ rotation(u*np.pi/180) @ np.array([1, 0])
        Ex = np.abs(value[0])
        Ey = np.abs(value[1])
        phi = np.angle(value[1]) - np.angle(value[0])
        epsilon = 0.5 * np.arcsin((2*Ex*Ey*np.sin(phi)) / (Ex**2 + Ey**2))
        alpha = 0.5 * np.arctan2(2*Ex*Ey*np.cos(phi), Ex**2 - Ey**2)

        a = np.cos(epsilon)
        b = np.sin(epsilon)

        t = np.linspace(0, 2*np.pi, 500)
        x = a*np.cos(t)*np.cos(alpha) - b*np.sin(t)*np.sin(alpha)
        y = a*np.cos(t)*np.sin(alpha) + b*np.sin(t)*np.cos(alpha)
        X = np.linspace(-1, 1, 500)

        ax.plot(x, y)
        if abs(epsilon) > 1e-16:
            i = 400 if epsilon < 0 else 100
            dx = x[i+1] - x[i]
            dy = y[i+1] - y[i]
            ax.annotate('', xy=(x[i]+dx, y[i]+dy), xytext=(x[i], y[i]),
                        arrowprops=dict(arrowstyle='->', color='red', lw=2))
        ax.plot(X*np.cos(alpha), np.sin(alpha)*X, 'b--', alpha=0.5)
        ax.plot(X*np.cos(alpha-np.pi/2), np.sin(alpha-np.pi/2)*X, 'g--', alpha=0.5)
        ax.axhline(0, color='gray', linewidth=0.5)
        ax.axvline(0, color='gray', linewidth=0.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{label} | input={u:.1f}°\nα={alpha*180/np.pi:.1f}°, ε={epsilon*180/np.pi:.1f}°')
        ax.set_xlabel('Ex')
        ax.set_ylabel('Ey')

    plt.tight_layout()
    plt.show()
#%%
for u in np.linspace(90, 180, 9):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    for ax, (J, label) in zip(axes, [(J2, 'J2'), (J2_fit, 'J2_fit')]):
        value = J @ rotation(u*np.pi/180) @ np.array([1, 0])
        Ex = np.abs(value[0])
        Ey = np.abs(value[1])
        phi = np.angle(value[1]) - np.angle(value[0])
        epsilon = 0.5 * np.arcsin((2*Ex*Ey*np.sin(phi)) / (Ex**2 + Ey**2))
        alpha = 0.5 * np.arctan2(2*Ex*Ey*np.cos(phi), Ex**2 - Ey**2)

        a = np.cos(epsilon)
        b = np.sin(epsilon)

        t = np.linspace(0, 2*np.pi, 500)
        x = a*np.cos(t)*np.cos(alpha) - b*np.sin(t)*np.sin(alpha)
        y = a*np.cos(t)*np.sin(alpha) + b*np.sin(t)*np.cos(alpha)
        X = np.linspace(-1, 1, 500)

        ax.plot(x, y)
        if abs(epsilon) > 1e-16:
            i = 400 if epsilon < 0 else 100
            dx = x[i+1] - x[i]
            dy = y[i+1] - y[i]
            ax.annotate('', xy=(x[i]+dx, y[i]+dy), xytext=(x[i], y[i]),
                        arrowprops=dict(arrowstyle='->', color='red', lw=2))
        ax.plot(X*np.cos(alpha), np.sin(alpha)*X, 'b--', alpha=0.5)
        ax.plot(X*np.cos(alpha-np.pi/2), np.sin(alpha-np.pi/2)*X, 'g--', alpha=0.5)
        ax.axhline(0, color='gray', linewidth=0.5)
        ax.axvline(0, color='gray', linewidth=0.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{label} | input={u:.1f}°\nα={alpha*180/np.pi:.1f}°, ε={epsilon*180/np.pi:.1f}°')
        ax.set_xlabel('Ex')
        ax.set_ylabel('Ey')

    plt.tight_layout()
    plt.show()
# %%
print(np.conj(J1.T))
print(np.conj(J2.T))
j1iinv = np.conj(J1.T)
j2iinv = np.conj(J2.T)
# %%
fig, ax = plt.subplots()
Ex = np.abs(j1iinv[0,0])
Ey = np.abs(j1iinv[1,0])
phi = np.angle(j2iinv[1,0]) - np.angle(j2iinv[0,0])
epsilon = 0.5 * np.arcsin((2*Ex*Ey*np.sin(phi)) / (Ex**2 + Ey**2))
alpha = 0.5 * np.arctan2(2*Ex*Ey*np.cos(phi), Ex**2 - Ey**2)

a = np.cos(epsilon)
b = np.sin(epsilon)

t = np.linspace(0, 2*np.pi, 500)
x = a*np.cos(t)*np.cos(alpha) - b*np.sin(t)*np.sin(alpha)
y = a*np.cos(t)*np.sin(alpha) + b*np.sin(t)*np.cos(alpha)
X = np.linspace(-1, 1, 500)

ax.plot(x, y)
if abs(epsilon) > 1e-16:
    i = 400 if epsilon < 0 else 100
    dx = x[i+1] - x[i]
    dy = y[i+1] - y[i]
    ax.annotate('', xy=(x[i]+dx, y[i]+dy), xytext=(x[i], y[i]),
                arrowprops=dict(arrowstyle='->', color='red', lw=2))
ax.plot(X*np.cos(alpha), np.sin(alpha)*X, 'b--', alpha=0.5)
ax.plot(X*np.cos(alpha-np.pi/2), np.sin(alpha-np.pi/2)*X, 'g--', alpha=0.5)
ax.axhline(0, color='gray', linewidth=0.5)
ax.axvline(0, color='gray', linewidth=0.5)
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)
ax.set_title(f'{label} | input={u:.1f}°\nα={alpha*180/np.pi:.1f}°, ε={epsilon*180/np.pi:.1f}°')
ax.set_xlabel('Ex')
ax.set_ylabel('Ey')
plt.show()
# %%
