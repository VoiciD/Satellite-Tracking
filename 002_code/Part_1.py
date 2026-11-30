#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
import matplotlib.pyplot as plt
import skyfield
import datetime as dt # for handling dates
from pytz import timezone # for using predefined time zones 
from skyfield import almanac
from skyfield.api import Topos, load
import cartopy as cp
import cartopy.crs as ccrs


# In[3]:


from skyfield.api import EarthSatellite

ts = load.timescale()
line1 = '1 57175U 23091K   26329.43334674  .00007350  00000-0  23500-3 0  9994'
line2 = '2 57175  97.4860  34.3124 0007423 262.1337  97.9062 15.32718166188974'
satellite = EarthSatellite(line1,line2,'CubeBel-2',ts)
print(satellite)
print(satellite.epoch.utc_jpl())


# In[4]:


t = ts.now()                    #time set to current time
geocentric = satellite.at(t)
print(geocentric.xyz.km)        #Current position of the satellite in x,y,z koordinates in km. Based on GCRS cordinates
#two methods for the subpoint
#first:using WGS84 geodata, subpoint_of() -> subpoint of the satellite direclty below (long and lat of the sat on the earths surface)
# but with a height of 0 above the WGS84 ellipsoid
subpoint = geocentric.subpoint()
print('Latitude:', subpoint.latitude)
print('Longitude:', subpoint.longitude)
print('Elevation (m):', int(subpoint.elevation.m))
print('Lat. Long. as float:',subpoint.latitude.degrees,subpoint.longitude.degrees)
t.utc_strftime()


# In[5]:


# Create Map 
fig = plt.figure(figsize=(16,10))  # create a figure object
ax = fig.add_subplot(projection=ccrs.PlateCarree())
ax.coastlines()
ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
ax.stock_img()

# Define Timeline at december 7th from 12am to 20pm
timeline = ts.utc(2026, #year
                  12, #month
                  7, #day
                  np.arange(8,12,0.01), #hours in 36s steps
                  0, #minutes
                  0) #seconds
#calculating subpoints for the timeline
geocentric = satellite.at(timeline) #geocentric coordinates
subpoint = geocentric.subpoint() #subpoint on earths surface with the same lat and long as the satellite at that time
#data of the subpoints
lon = subpoint.longitude.degrees
lat = subpoint.latitude.degrees
times = timeline.utc_datetime()


#marking the start and end points of each orbit. Each orbit starts where the 0 lat is crossed
orbit_idx = np.where((lat[:-1] < 0) & (lat[1:] >= 0))[0] + 1 #finding the crossings
bounds = np.concatenate(([0], orbit_idx, [len(lat)])) #join the sequences of each orbit

colors = plt.cm.tab10(np.linspace(0, 1, 10))
for n in range(len(bounds) - 1):
    i0 = bounds[n]
    i1 = min(bounds[n + 1], len(lat) - 1)
    seg_lon = lon[i0:i1 + 1].copy()
    seg_lat = lat[i0:i1 + 1].copy()
    jumps = np.where(np.abs(np.diff(seg_lon)) > 180)[0]
    seg_lon[jumps + 1] = np.nan
    seg_lat[jumps + 1] = np.nan
    c = colors[n % 10]
    t0 = times[i0].strftime("%H:%M")
    t1 = times[i1].strftime("%H:%M")
    ax.plot(seg_lon, seg_lat, "-", color=c, lw=1.5,
            transform=ccrs.PlateCarree(),
            label=f"Orbit {n+1}: {t0}–{t1} UTC")
    ax.plot(lon[i0], lat[i0], "o", color="lime", mec="k", ms=8, zorder=5,
            transform=ccrs.PlateCarree())
    ax.plot(lon[i1], lat[i1], "s", color="k", ms=6, zorder=5,
            transform=ccrs.PlateCarree())
    ax.annotate(f"{n+1}", xy=(lon[i0], lat[i0]),
                xytext=(6, 6), textcoords="offset points",
                fontsize=11, weight="bold", color="k",
                bbox=dict(boxstyle="circle,pad=0.15", fc=c, ec="k", alpha=0.9),
                zorder=6)


# Position of the Groundstation in Bremen
ax.plot(8.793, 53.072,  "r*", ms=12, transform=ccrs.PlateCarree())
ax.text(8.793 + 2, 53.072 - 3, "Bremen", fontsize=14,transform=ccrs.PlateCarree())

ax.set_title("Orbital paths of CubeBel-2 on 2026-12-07 between 8am and 12am")
ax.legend(loc="lower left", ncol=2, fontsize=12)
plt.show()


# In[6]:


threshold_elev = 10 #only passes over 10 elevation should be accounted for
bremen = Topos(53.0715802269641, 8.793446544182066)
difference = satellite - bremen
topocentric = difference.at(timeline)
elev, az, distance = topocentric.altaz()
tlist = timeline.utc_datetime()

elev_idx = np.where(elev.degrees >= threshold_elev)
print(elev_idx)
print("First observation window:",tlist[162],"to",tlist[172])
print("Second observation window:",tlist[318],"to",tlist[326])
print("Peak Elevation first observation window",np.max(elev.degrees[162:172]))
print("Peak Elevation second observation window",np.max(elev.degrees[318:326]))
print("Lowest distance $R_\mathrm{Sat}$ between CubeBel-2 and the groundstation in the first observation window:",np.min(distance.km[162:172]))
print("Lowest distance $R_\mathrm{Sat}$ between CubeBel-2 and the groundstation in the second observation window:",np.min(distance.km[318:326]))


# In[7]:


plt.figure()
plt.subplot(211)
plt.plot(tlist,az.degrees)
plt.title("Azimuth $A$")
plt.ylabel("$A$ in $\\degree$")
plt.xlabel("Timline")
plt.vlines(tlist[162],10,200,'g',label = 'start')
plt.vlines(tlist[172],10,200,'r',label = 'stop')
plt.vlines(tlist[318],200,350,'g')
plt.vlines(tlist[326],200,350,'r')
plt.legend()
plt.grid()
plt.subplot(212)
plt.plot(tlist,elev.degrees)
plt.title("Elevation $E$")
plt.ylabel("$E$ in $\\degree$")
plt.xlabel("Timline")
plt.grid()
plt.vlines(tlist[162],10,50,'g',label = 'start')
plt.vlines(tlist[172],10,50,'r',label = 'stop')
plt.vlines(tlist[318],10,50,'g')
plt.vlines(tlist[326],10,50,'r')
plt.tight_layout()
plt.legend()

plt.figure()
plt.plot(tlist,distance.km)
plt.title("Distance $R_\mathrm{Sat}$ Satellite to Groundstation")
plt.ylabel("$R_\mathrm{Sat}$ in km")
plt.xlabel("Timline")
plt.vlines(tlist[162],1000,2000,'g',label = 'start')
plt.vlines(tlist[172],1000,2000,'r',label = 'stop')
plt.vlines(tlist[318],1000,2000,'g')
plt.vlines(tlist[326],1000,2000,'r')
plt.tight_layout()
plt.grid()
plt.legend()


# In[34]:


f0 = 436.99
c = 3*10**8



hours = np.arange(8, 12, 0.01)            # 36-s-Schritte, 400 Samples
timeline = ts.utc(2026, 12, 7, hours, 0, 0)


_, _, rng, _, _, rng_rate = topocentric.frame_latlon_and_rates(bremen)

rr      = rng_rate.km_per_s * 1000        # m/s, >0 = entfernt sich
doppler = -f0 * rr / c                    # Hz

d_plot = np.where(elev.degrees > threshold_elev, doppler / 1e3, np.nan)   # NaN trennt die Passes

plt.figure()
plt.title("Doppler Shift for $f_\\mathrm{0}=436.99\\text{ MHz}$")
plt.plot(tlist,d_plot)
plt.ylabel("Dopplershift in kHz")
plt.xlabel("Zeit 2026-12-07 (h UTC)")
plt.grid()
plt.tight_layout()





