import numpy as np
import matplotlib.pyplot as plt

t=np.linspace(0,1,1000)

A_c=float(input("Enter carrier amplitude: "))
f_c=float(input("Enter carrier frequency: "))
A_m=float(input("Enter message amplitude: "))
f_m=float(input("Enter message frequency: "))
beta=float(input("Enter modulation index: "))

modulator=A_m*np.cos(2*np.pi*f_m*t)
carrier=A_c*np.cos(2*np.pi*f_c*t)
fm_signal=A_c*np.cos(2*np.pi*f_c*t+beta*np.sin(2*np.pi*f_m*t))

plt.figure(figsize=(12,6))

plt.subplot(3,1,1)
plt.plot(t,modulator,'red')
plt.title("Frequency Modulation (FM)")
plt.ylabel("Message")

plt.subplot(3,1,2)
plt.plot(t,carrier,'black')
plt.ylabel("Carrier")

plt.subplot(3,1,3)
plt.plot(t,fm_signal,'green')
plt.ylabel("FM Signal")
plt.xlabel("Time")

plt.tight_layout()
plt.show()