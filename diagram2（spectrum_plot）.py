import pandas as pd
import matplotlib.pyplot as plt
import re

# 设置字体为Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12

# 手动读取和解析文件
wavelength = []
intensity1 = []
intensity2 = []

with open('稀释3倍版S1(2).csv', 'r', encoding='utf-8') as f:
    for line in f:
        # 清理行数据
        line = line.strip().replace('"', '').replace(',', ' ')
        parts = line.split()

        # 尝试解析数据行（应该有3个数值）
        if len(parts) >= 2:
            try:
                w = float(parts[0])
                i1 = float(parts[1])
                # 检查是否是合理的波长范围
                if 300 <= w <= 700:
                    wavelength.append(w)
                    intensity1.append(i1)
                    if len(parts) >= 3:
                        intensity2.append(float(parts[2]))
                    else:
                        intensity2.append(0)
            except:
                continue

print(f"成功读取 {len(wavelength)} 个数据点")
print(f"波长范围: {min(wavelength):.1f} - {max(wavelength):.1f} nm")

# 创建图形
fig, ax = plt.subplots(figsize=(8, 6))
# ax.set_facecolor('#FFFACD')
# fig.patch.set_facecolor('#FFFACD')

# 绘制曲线
ax.plot(wavelength, intensity1, color='#FF8C00', linewidth=2, label='Sample emission at 353 nm')
if max(intensity2) > 0:
    ax.plot(wavelength, intensity2, color='#9ACD32', linewidth=2, label='Blank control at 353 nm')

# 在顶部添加QY标注
ax.text(0.5, 0.98, 'QY = 66.53%', transform=ax.transAxes,
        fontsize=14, fontfamily='Times New Roman', fontweight='bold',
        ha='center', va='top')

# 设置坐标轴标签（Times New Roman字体）
ax.set_xlabel('Wavelength (nm)', fontsize=12, fontfamily='Times New Roman')
ax.set_ylabel('Intensity (a. u.)', fontsize=12, fontfamily='Times New Roman')
ax.set_xlim(300, 700)

# 设置图例（Times New Roman字体）
ax.legend(loc='upper right', fontsize=11, prop={'family': 'Times New Roman'})

# 设置刻度标签字体
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontname('Times New Roman')

plt.tight_layout()
plt.savefig('spectrum_plot.png', dpi=300, bbox_inches='tight', facecolor='#FFFACD')
plt.show()