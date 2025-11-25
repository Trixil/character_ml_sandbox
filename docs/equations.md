k_SPD = speed forgiveness factor = 3 
k_STB = stability penalty (maybe 0.3)  
HIT      = (k_SPD*SPD_user / (k_SPD*SPD_user + SPD_mon)) - (1-HP/HP_max)*(STB_cap + 1 -STB)/STB_cap 

DMG_MEL  = MEL/ARM + SHP*(STM/STM_cap)
DMG_MAG  = (MAG + MAN)/RES + 

k_CRIT   = crit forgiveness factor (≈ 0.1)
CRIT_chance    = k_CRIT*PRC_user / (k_CRIT*PRC_user + PRC_mon)

CRIT_DMG_mel = (3 + 2*(INT/INT_cap))*DMG_MEL
CRIT_DMG_mag = (3 + 2*(INT/INT_cap))*DMG_MAG

DMG_GRD_mel = (1 - END/END_cap)*DMG_MEL 
DMG_GRD_mag = DMG_MAG
k_EVA = evade forgiveness = 1
EVA =   (k_EVA*SPD_user / (k_EVA*SPD_user + SPD_mon))