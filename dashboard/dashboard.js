/**
 * 智能微电网EMS可视化仪表盘 - JavaScript
 */

// 全局变量
let scheduleData = [];
let currentHour = 0;
let isPlaying = false;
let playInterval = null;

// 图表实例
let loadChart = null;
let renewableChart = null;
let costChart = null;
let renewableGauge = null;
let curtailmentGauge = null;
let costGauge = null;

// 初始化
document.addEventListener('DOMContentLoaded', function() {
    initCharts();
    loadData();
    setupEventListeners();
});

/**
 * 初始化所有图表
 */
function initCharts() {
    // 负荷曲线
    loadChart = echarts.init(document.getElementById('loadChart'));
    
    // 新能源出力曲线
    renewableChart = echarts.init(document.getElementById('renewableChart'));
    
    // 成本曲线
    costChart = echarts.init(document.getElementById('costChart'));
    
    // 环形指标
    renewableGauge = echarts.init(document.getElementById('renewableGauge'));
    curtailmentGauge = echarts.init(document.getElementById('curtailmentGauge'));
    costGauge = echarts.init(document.getElementById('costGauge'));
    
    // 设置环形指标
    setGaugeOptions();
    
    // 窗口大小改变时重新调整图表
    window.addEventListener('resize', function() {
        loadChart.resize();
        renewableChart.resize();
        costChart.resize();
        renewableGauge.resize();
        curtailmentGauge.resize();
        costGauge.resize();
    });
}

/**
 * 设置环形指标选项
 */
function setGaugeOptions() {
    const gaugeOption = {
        series: [{
            type: 'gauge',
            startAngle: 90,
            endAngle: -270,
            pointer: { show: false },
            progress: {
                show: true,
                overlap: false,
                roundCap: true,
                clip: false,
                itemStyle: { borderWidth: 1, borderColor: '#464646' }
            },
            axisLine: { lineStyle: { width: 8, color: [[1, 'rgba(0, 212, 255, 0.2)']] } },
            splitLine: { show: false },
            axisTick: { show: false },
            axisLabel: { show: false },
            data: [{ value: 0 }],
            detail: { show: false }
        }]
    };
    
    renewableGauge.setOption({
        series: [{
            ...gaugeOption.series[0],
            progress: { show: true, itemStyle: { color: '#00ff88' } },
            data: [{ value: 97.1 }]
        }]
    });
    
    curtailmentGauge.setOption({
        series: [{
            ...gaugeOption.series[0],
            progress: { show: true, itemStyle: { color: '#ff9f43' } },
            data: [{ value: 2.9 }]
        }]
    });
    
    costGauge.setOption({
        series: [{
            ...gaugeOption.series[0],
            progress: { show: true, itemStyle: { color: '#00d4ff' } },
            data: [{ value: 87.4 }]
        }]
    });
}

/**
 * 加载CSV数据
 */
function loadData() {
    // 尝试加载最新的调度结果文件
    fetch('../schedule_aligned_20260306_192722.csv')
        .then(response => {
            if (!response.ok) {
                // 如果文件不存在，使用模拟数据
                console.log('使用模拟数据');
                useMockData();
                return;
            }
            return response.text();
        })
        .then(text => {
            if (text) {
                parseCSV(text);
            }
        })
        .catch(error => {
            console.error('加载数据失败:', error);
            useMockData();
        });
}

/**
 * 解析CSV数据
 */
function parseCSV(text) {
    const lines = text.trim().split('\n');
    const headers = lines[0].split(',');
    
    scheduleData = [];
    
    for (let i = 1; i < lines.length; i++) {
        const values = lines[i].split(',');
        const row = {};
        
        headers.forEach((header, index) => {
            row[header.trim()] = parseFloat(values[index]) || values[index];
        });
        
        scheduleData.push(row);
    }
    
    console.log('数据加载完成:', scheduleData.length, '条记录');
    
    // 更新图表
    updateCharts();
    
    // 显示第0小时的数据
    updateDisplay(0);
}

/**
 * 使用模拟数据
 */
function useMockData() {
    // 生成24小时的模拟数据
    scheduleData = [];
    
    for (let hour = 0; hour < 24; hour++) {
        scheduleData.push({
            hour: hour,
            WT: 40 + Math.random() * 20,
            PV: hour >= 6 && hour <= 18 ? (hour - 6) * 3 + Math.random() * 5 : 0,
            Load: 200 + Math.random() * 50,
            P_DG: 5 + Math.random() * 3,
            P_ch: Math.random() > 0.5 ? Math.random() * 5 : 0,
            P_dis: Math.random() > 0.5 ? Math.random() * 5 : 0,
            P_Grid_in: 100 + Math.random() * 50,
            P_Grid_out: Math.random() > 0.7 ? Math.random() * 30 : 0,
            SOC: 0.5 + Math.sin(hour / 24 * Math.PI) * 0.2,
            total_cost: 3000 + Math.random() * 1000,
            env_cost: 500 + Math.random() * 200
        });
    }
    
    console.log('使用模拟数据');
    updateCharts();
    updateDisplay(0);
}

/**
 * 更新图表
 */
function updateCharts() {
    const hours = scheduleData.map(d => d.hour + ':00');
    
    // 负荷曲线
    loadChart.setOption({
        grid: { top: 10, right: 10, bottom: 20, left: 40 },
        xAxis: {
            type: 'category',
            data: hours,
            axisLine: { lineStyle: { color: 'rgba(255,255,255,0.3)' } },
            axisLabel: { color: '#a0aec0', fontSize: 10 }
        },
        yAxis: {
            type: 'value',
            axisLine: { lineStyle: { color: 'rgba(255,255,255,0.3)' } },
            axisLabel: { color: '#a0aec0', fontSize: 10 },
            splitLine: { lineStyle: { color: 'rgba(255,255,255,0.1)' } }
        },
        series: [{
            type: 'bar',
            data: scheduleData.map(d => d.Load),
            itemStyle: {
                color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                    { offset: 0, color: '#00d4ff' },
                    { offset: 1, color: 'rgba(0, 212, 255, 0.1)' }
                ])
            }
        }]
    });
    
    // 新能源出力曲线
    renewableChart.setOption({
        grid: { top: 10, right: 10, bottom: 20, left: 40 },
        xAxis: {
            type: 'category',
            data: hours,
            axisLine: { lineStyle: { color: 'rgba(255,255,255,0.3)' } },
            axisLabel: { color: '#a0aec0', fontSize: 10 }
        },
        yAxis: {
            type: 'value',
            axisLine: { lineStyle: { color: 'rgba(255,255,255,0.3)' } },
            axisLabel: { color: '#a0aec0', fontSize: 10 },
            splitLine: { lineStyle: { color: 'rgba(255,255,255,0.1)' } }
        },
        series: [
            {
                name: '风电',
                type: 'bar',
                stack: 'total',
                data: scheduleData.map(d => d.WT),
                itemStyle: { color: '#00d4ff' }
            },
            {
                name: '光伏',
                type: 'bar',
                stack: 'total',
                data: scheduleData.map(d => d.PV),
                itemStyle: { color: '#ff9f43' }
            }
        ]
    });
    
    // 成本曲线
    costChart.setOption({
        grid: { top: 10, right: 10, bottom: 20, left: 50 },
        xAxis: {
            type: 'category',
            data: hours,
            axisLine: { lineStyle: { color: 'rgba(255,255,255,0.3)' } },
            axisLabel: { color: '#a0aec0', fontSize: 10 }
        },
        yAxis: {
            type: 'value',
            axisLine: { lineStyle: { color: 'rgba(255,255,255,0.3)' } },
            axisLabel: { color: '#a0aec0', fontSize: 10 },
            splitLine: { lineStyle: { color: 'rgba(255,255,255,0.1)' } }
        },
        series: [{
            type: 'line',
            data: scheduleData.map(d => d.total_cost),
            smooth: true,
            lineStyle: { color: '#00d4ff', width: 2 },
            areaStyle: {
                color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                    { offset: 0, color: 'rgba(0, 212, 255, 0.3)' },
                    { offset: 1, color: 'rgba(0, 212, 255, 0)' }
                ])
            }
        }]
    });
}

/**
 * 更新显示
 */
function updateDisplay(hour) {
    if (hour < 0 || hour >= scheduleData.length) return;
    
    const data = scheduleData[hour];
    currentHour = hour;
    
    // 更新关键指标
    document.getElementById('totalLoad').textContent = data.Load.toFixed(2);
    document.getElementById('renewableOutput').textContent = (data.WT + data.PV).toFixed(2);
    document.getElementById('socValue').textContent = (data.SOC * 100).toFixed(1);
    document.getElementById('currentPrice').textContent = '0.750';
    
    // 更新时间
    document.getElementById('currentTime').textContent = `H${hour.toString().padStart(2, '0')}:00`;
    document.getElementById('currentHour').textContent = hour;
    
    // 更新拓扑图功率
    document.getElementById('pvPower').textContent = data.PV.toFixed(1) + ' MW';
    document.getElementById('wtPower').textContent = data.WT.toFixed(1) + ' MW';
    document.getElementById('essPower').textContent = (data.P_dis - data.P_ch).toFixed(1) + ' MW';
    document.getElementById('loadPower').textContent = data.Load.toFixed(1) + ' MW';
    document.getElementById('gridPower').textContent = (data.P_Grid_in - data.P_Grid_out).toFixed(1) + ' MW';
    
    // 更新成本
    document.getElementById('totalCost').textContent = data.total_cost.toFixed(2) + ' 元';
    document.getElementById('envCost').textContent = data.env_cost.toFixed(2) + ' 元';
    
    // 更新进度条
    const progress = (hour / 23) * 100;
    document.getElementById('progressFill').style.width = progress + '%';
    document.getElementById('playbackTime').textContent = 
        `${Math.floor(hour / 60).toString().padStart(2, '0')}:${(hour % 60).toString().padStart(2, '0')}`;
    
    // 更新预测（下一时段）
    if (hour < scheduleData.length - 1) {
        const nextData = scheduleData[hour + 1];
        document.getElementById('forecastLoad').textContent = nextData.Load.toFixed(2) + ' MW';
        document.getElementById('forecastPV').textContent = nextData.PV.toFixed(2) + ' MW';
        document.getElementById('forecastWT').textContent = nextData.WT.toFixed(2) + ' MW';
        document.getElementById('forecastPrice').textContent = '0.760 元/kWh';
    }
}

/**
 * 设置事件监听器
 */
function setupEventListeners() {
    // 播放按钮
    document.getElementById('playBtn').addEventListener('click', startPlayback);
    document.getElementById('pauseBtn').addEventListener('click', pausePlayback);
    
    // DRL切换按钮
    document.getElementById('drlToggleBtn').addEventListener('click', toggleDRL);
    
    // 导航标签
    document.querySelectorAll('.nav-tab').forEach(tab => {
        tab.addEventListener('click', function() {
            document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
            this.classList.add('active');
        });
    });
}

/**
 * 开始播放
 */
function startPlayback() {
    if (isPlaying) return;
    
    isPlaying = true;
    document.getElementById('playBtn').style.display = 'none';
    document.getElementById('pauseBtn').style.display = 'flex';
    
    playInterval = setInterval(() => {
        currentHour++;
        if (currentHour >= scheduleData.length) {
            currentHour = 0;
        }
        updateDisplay(currentHour);
    }, 1000); // 每秒更新一小时
}

/**
 * 暂停播放
 */
function pausePlayback() {
    isPlaying = false;
    document.getElementById('playBtn').style.display = 'flex';
    document.getElementById('pauseBtn').style.display = 'none';
    
    if (playInterval) {
        clearInterval(playInterval);
        playInterval = null;
    }
}

/**
 * 切换DRL状态
 */
function toggleDRL() {
    const btn = document.getElementById('drlToggleBtn');
    const isActive = btn.classList.contains('btn-primary');
    
    if (isActive) {
        btn.classList.remove('btn-primary');
        btn.classList.add('btn-secondary');
        btn.innerHTML = '<i class="fas fa-power-off mr-2"></i>暂不接入（可随时开启）';
    } else {
        btn.classList.remove('btn-secondary');
        btn.classList.add('btn-primary');
        btn.innerHTML = '<i class="fas fa-check mr-2"></i>已接入 DRL';
    }
}
