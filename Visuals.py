import sys
from PyQt6.QtWidgets import *
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas, NavigationToolbar2QT as NavigationToolbar
import matplotlib.pyplot as plt
import math
from csv import writer
import numpy as np

#variables
time_slice = 200

BOUNCES_MAX = 5
C_OF_R = 0.8
SPECIFIC_GAS_CONSTANT_DRY_AIR = 287.05

def bounce_calc(u,g,angle,h,c):
    bounce_count = 0
    start_x = 0
    x_array = []
    y_array = []
    total_t = 0
    while bounce_count < BOUNCES_MAX:
        proj = Projectile(u,g,angle,h)
        h = 0
        proj.start_x = start_x
        proj.populate()
        u_y = proj.u_y*c
        u = math.sqrt(u_y**2+proj.u_x**2)
        bounce_count+=1
        start_x = proj.x_array[-2]
        x_array += proj.x_array
        y_array += proj.y_array
        total_t += proj.t_array[-2]
        del proj
    return x_array,y_array,total_t

def get_coords(u,g,angle,h,t):
    angle = math.radians(angle)
    x = u*math.cos(angle)*t
    y = u*math.sin(angle)*t - (g*t**2)/2+h
    range = math.sqrt((u**2*t**2)-(g*t**3*u*math.sin(angle))+(g**2*t**4)/4)
    return x,y,range

def angle_solver(u,g,h,wanted_x,wanted_y):
    a = (g * wanted_x**2)/(2*u**2)
    b = -wanted_x
    c = wanted_y - h + a
    discrim = b**2 - 4*a*c
    angle_high = math.degrees(math.atan((-b + math.sqrt(discrim))/(2*a)))
    angle_low = math.degrees(math.atan((-b - math.sqrt(discrim))/(2*a)))
    return angle_high,angle_low

def min_u_solver(g,h,wanted_x,wanted_y ):
    wanted_y = wanted_y-h
    min_u_angle = math.degrees(math.atan((wanted_y + math.sqrt(wanted_x**2 + wanted_y**2))/(wanted_x)))
    min_u = g * (wanted_y + math.sqrt(wanted_x**2 + wanted_y**2))
    min_u = math.sqrt(min_u)
    return min_u,min_u_angle

def r_angle_solver(u,g,h):
    theta_max = math.asin(1/(math.sqrt(2 + (2*g*h/u**2))))
    theta_max = math.degrees(theta_max)
    return theta_max

def bounding_parabola(u,g,h,range):
    x_step = range/200
    x_array = []
    y_array = []
    y = u**2/(2*g)
    x = 0
    while y >= 0:
        y = u**2/(2*g) - (g*x**2)/(2*u**2) + h
        x_array.append(x)
        y_array.append(y)
        x+=x_step
    return x_array,y_array

class Projectile():
    def __init__ (self,u,g,angle,h):
        self.u = u
        self.g = g
        self.h = h
        self.angle = math.radians(angle)
        self.u_x = u*math.cos(self.angle)
        self.u_y = u*math.sin(self.angle) 
        self.x = 0
        self.start_x =0
        self.y = 0
        self.v = self.u
        self.v_x = self.u_x
        self.v_y = self.u_y
        self.a_x = 0
        self.a_y = -self.g
        self.a = math.sqrt(self.a_x**2 + self.a_y**2)
        self.t = 0
        self.time_step = (2*self.u_y)/(time_slice*self.g)
        self.tan_angle = math.tan(self.angle)
        #to save processor, reducing
        self.traj = (1 + self.tan_angle**2)/(2*self.u**2)
        self.x_array = []
        self.y_array = []
        self.v_x_array = []
        self.v_y_array = []
        self.v_array = []
        self.t_array = []
        self.range_array = []
        self.top_x = (self.u**2*self.tan_angle)/(self.g*(1+self.tan_angle**2))
        self.top_y = self.top_x*self.tan_angle - (self.g*self.top_x**2*self.traj)+self.h
        self.x_max = self.time_step*time_slice*self.u_x
        self.range = 0
        try:    
            self.r_t_min = ((3*self.u)*(math.sin(self.angle) - math.sqrt(math.sin(self.angle)**2-8/9)))/(2*self.g)
            self.r_t_max = ((3*self.u)*(math.sin(self.angle) + math.sqrt(math.sin(self.angle)**2-8/9)))/(2*self.g) 
            self.validation_r_t = True
        except:
            self.validation_r_t = False
        self.bounces = 0
        self.air_res_factor = 1
        self.cd = 0

    def acceleration_air_res(self,mass:float):
        self.a_x = -(math.cos(self.angle)*(self.air_res_factor*self.v**2))/mass
        self.a_y = -self.g - (math.sin(self.angle)*(self.air_res_factor*self.v**2))/mass
        self.a = math.sqrt(self.a_x**2 + self.a_y**2)
    
    def velocity(self):
        self.v_x = self.u_x + self.a_x*self.t
        self.v_y = self.u_y + self.a_y * self.t
        self.v = math.sqrt(self.v_x**2 + self.v_y**2)
        self.v_array.append(self.v)
        self.v_x_array.append(self.v_x)
        self.v_y_array.append(self.v_y)
 
    def position(self):
        self.x = self.start_x + self.u_x * self.t + (self.a_x*self.t**2)/2
        self.y = self.h + self.u_y*self.t + (self.a_y*self.t**2)/2
        self.x_array.append(self.x)
        self.y_array.append(self.y)

    def time(self):
        self.t += self.time_step
        self.t_array.append(self.t)

    def air_res_factor_calc(self,drag_coefficient,cross_sectional_area,temperature,mass):
        #res_force = mass*self.a
        #air_pressure = res_force/cross_sectional_area
        #air_density = 1.225*(288.15/(temperature+273.15)) #(air_pressure)/(SPECIFIC_GAS_CONSTANT_DRY_AIR*(temperature + 273))
        #self.air_res_factor = (drag_coefficient*air_density*cross_sectional_area)/(2*mass)
        self.air_res_factor = (drag_coefficient*self.a)/(2*SPECIFIC_GAS_CONSTANT_DRY_AIR*(temperature + 273))

    def range_origin(self):
        self.range = math.sqrt(self.x**2 + self.y**2)
        self.range_array.append(self.range)

    def populate(self):
        while self.y >= 0:
            self.velocity()
            self.position()
            self.time()

    def populate_7(self,lower_limiter):
        while self.y >= lower_limiter:
            self.velocity()
            self.range_origin()
            self.position()
            self.time()

    def populate_drag(self,drag_coefficient,cross_sectional_area,temperature,mass):
        while self.y >= 0:
            self.time()
            self.acceleration_air_res(mass)
            self.air_res_factor_calc(drag_coefficient,cross_sectional_area,temperature,mass)
            self.position()
            self.velocity()

    def csv_saviour(self,file_name):
        cell_text = np.round([self.t_array,self.x_array,self.y_array,self.v_array,self.v_x_array,self.v_y_array])
        start_array = ["Time","x-coordinate","y-coordinate","Velocity","Velocity x","Velocity y",f"Angle = {str(round(math.degrees(self.angle)))}"]
        with open(file_name,"w",newline="") as wee:
            csv_writer = writer(wee)
            csv_writer.writerow(start_array)
            for a in range(len(self.t_array)):
                array = []
                for b in range(len(cell_text)): 
                    array.append(cell_text[b][a])
                csv_writer = writer(wee)
                csv_writer.writerow(array)

class MainWindow(QDialog):
    def __init__(self,parent = None):
        super(MainWindow,self).__init__(parent)
        self.setWindowTitle("Matplotlib Graph")
        self.figure = plt.figure()
        self.setGeometry(40,60,1200,600) 
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas,self)
        
        #Challenge Dropdown
        self.dropdown = QComboBox(self)
        self.dropdown.addItems(["Task 1&2","Task 3","Task 4","Task 5","Task 6","Task 7","Task 8","Task 9"])
        self.dropdown.activated.connect(self.plot)
        self.dropdown.setFixedSize(80,30)

        #Plot Button
        self.plot_button = QPushButton("Plot")
        self.plot_button.clicked.connect(self.plot)
        self.plot_button.setFixedSize(70,30)

        #Wanted X and Y boxes
        self.Wanted_X = QLineEdit()
        self.Wanted_X.setText("10")
        self.Wanted_X.setFixedSize(40,20)
        self.Wanted_X_label = QLabel("Wanted X")
        self.Wanted_X_label.setFixedSize(50,20)
        self.Wanted_X_layout = QHBoxLayout()
        self.Wanted_X_layout.addWidget(self.Wanted_X_label)
        self.Wanted_X_layout.addWidget(self.Wanted_X)

        self.Wanted_Y = QLineEdit()
        self.Wanted_Y.setText("10")
        self.Wanted_Y.setFixedSize(40,20)
        self.Wanted_Y_label = QLabel("Wanted Y")
        self.Wanted_Y_label.setFixedSize(50,20)
        self.Wanted_Y_layout = QHBoxLayout()
        self.Wanted_Y_layout.addWidget(self.Wanted_Y_label)
        self.Wanted_Y_layout.addWidget(self.Wanted_Y)

        self.Wanted_layout = QVBoxLayout()
        self.Wanted_layout.addLayout(self.Wanted_X_layout)
        self.Wanted_layout.addLayout(self.Wanted_Y_layout)

        #Wanted Coefficient of Resitution box(C)
        self.c_box = QLineEdit()
        self.c_box.setText("0.8")
        self.c_box.setFixedSize(40,20)
        self.c_label = QLabel("Coefficient\n       of\nRestitution")
        self.c_label.setFixedSize(60,50)

        self.c_layout = QHBoxLayout()
        self.c_layout.addWidget(self.c_label)
        self.c_layout.addWidget(self.c_box)

        #Shape Dropdown
        self.shape_dropdown = QComboBox(self)
        self.shape_list = ["Sphere","Half-sphere","Cone","Cube","Angled Cube","Long Cylinder","Short Cylinder","Streamlined Body","Streamlined Half-body"]
        self.drag_coefficient_list = [0.47,0.42,0.5,1.05,0.8,0.82,1.15,0.04,0.09]
        self.shape_dropdown.addItems(self.shape_list)
        self.shape_dropdown.setFixedSize(80,30)

        #Air Resistance Factor Boxes
        self.cross_sectional_area_box = QLineEdit()
        self.cross_sectional_area_box.setText("3.14")
        self.cross_sectional_area_box.setFixedSize(40,20)
        self.cross_sectional_area = QLabel("Area")
        self.cross_sectional_area.setFixedSize(30,20)
        self.cross_sectional_area_layout = QVBoxLayout()
        self.cross_sectional_area_layout.addWidget(self.cross_sectional_area)
        self.cross_sectional_area_layout.addWidget(self.cross_sectional_area_box)

        self.Mass_box = QLineEdit()
        self.Mass_box.setText("1")
        self.Mass_box.setFixedSize(40,20)
        self.Mass = QLabel("Mass")
        self.Mass.setFixedSize(30,20)
        self.Mass_layout = QVBoxLayout()
        self.Mass_layout.addWidget(self.Mass)
        self.Mass_layout.addWidget(self.Mass_box)

        self.Temperature_box = QLineEdit()
        self.Temperature_box.setText("15")
        self.Temperature_box.setFixedSize(40,20)
        self.Temperature = QLabel("Temperature")
        self.Temperature.setFixedSize(65,20)
        self.Temperature_layout = QVBoxLayout()
        self.Temperature_layout.addWidget(self.Temperature)
        self.Temperature_layout.addWidget(self.Temperature_box)

        #Sliders
        self.u_slider,self.u_label,self.u_layout = self.slider_setup(100,[1,100],50,1,"u = 50")
        self.u_slider.valueChanged.connect(self.change_slider_value)

        self.g_slider,self.g_label,self.g_layout = self.slider_setup(100,[10,1000],98,1,"g = 9.8")
        self.g_slider.valueChanged.connect(self.change_slider_value)

        self.angle_slider,self.angle_label,self.angle_layout = self.slider_setup(100,[10,900],450,1,"angle = 45.0")
        self.angle_slider.valueChanged.connect(self.change_slider_value)

        self.h_slider,self.h_label,self.h_layout = self.slider_setup(100,[0,1000],0,1,"h = 0.0")
        self.h_slider.valueChanged.connect(self.change_slider_value)

        #widget layout
        self.lay_out = QVBoxLayout()
        self.setLayout(self.lay_out)

        self.title = QLabel("Projectile Motion")
        self.title.setFixedWidth(150)

        self.main_layout = QHBoxLayout()
        self.main_layout.addWidget(self.toolbar)
        self.main_layout.addWidget(self.title)
        self.main_layout.addLayout(self.u_layout)
        self.main_layout.addLayout(self.g_layout)
        self.main_layout.addLayout(self.h_layout)
        self.main_layout.addLayout(self.angle_layout)
        self.main_layout.addLayout(self.c_layout)
        self.main_layout.addLayout(self.Wanted_layout)
        self.main_layout.addWidget(self.shape_dropdown)
        self.main_layout.addLayout(self.cross_sectional_area_layout)
        self.main_layout.addLayout(self.Mass_layout)
        self.main_layout.addLayout(self.Temperature_layout)
        self.main_layout.addWidget(self.plot_button)
        self.main_layout.addWidget(self.dropdown)

        self.lay_out.addLayout(self.main_layout)
        self.lay_out.addWidget(self.canvas)

        self.plot()

    def plot(self):
        text = self.dropdown.currentText()
        if text == "Task 1&2":
            #showing and hiding widgets
            self.layout_update()

            proj = Projectile(self.u_slider.value(),self.g_slider.value()/10,self.angle_slider.value()/10,self.h_slider.value()/10)
            proj.populate()
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.plot(proj.x_array,proj.y_array,"")
            ax.plot(proj.top_x,proj.top_y,'ro')
            ax.set_xlabel('X Distance')
            ax.set_ylabel('Y Distance')
            limiter = 1.1*max(max(proj.x_array),max(proj.y_array))
            ax.axis([0,limiter*(16/9),0,limiter])
            ax.legend(['Trajectory', f'Apogee = {round(proj.top_x,2),round(proj.top_y,2)}'])
            self.canvas.draw()
            del proj
        
        if text == "Task 3":
            self.layout_update()

            high_angle,low_angle = angle_solver(self.u_slider.value(),self.g_slider.value()/10,self.h_slider.value()/10,int(self.Wanted_X.text()),int(self.Wanted_Y.text()))
            min_u,min_u_angle = min_u_solver(self.g_slider.value()/10,self.h_slider.value()/10,int(self.Wanted_X.text()),int(self.Wanted_Y.text())) 
            proj_min_u = Projectile(min_u,self.g_slider.value()/10,min_u_angle,self.h_slider.value()/10)
            proj_min_u.populate()   
            proj_high = Projectile(self.u_slider.value(),self.g_slider.value()/10,high_angle,self.h_slider.value()/10)
            proj_high.populate()
            proj_low = Projectile(self.u_slider.value(),self.g_slider.value()/10,low_angle,self.h_slider.value()/10)
            proj_low.populate()
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.plot(proj_high.x_array,proj_high.y_array)
            ax.plot(proj_low.x_array,proj_low.y_array)
            ax.plot(proj_min_u.x_array,proj_min_u.y_array)
            ax.plot(int(self.Wanted_X.text()),int(self.Wanted_Y.text()),'ro',markersize = 5)
            limiter = 1.1*max(max(max(proj_high.x_array),max(proj_low.x_array),max(proj_min_u.x_array)),max(max(proj_high.y_array),max(proj_low.y_array),max(proj_min_u.y_array)))
            ax.axis([0,limiter*(16/9),0,limiter])   
            ax.set_xlabel('X Distance')
            ax.set_ylabel('Y Distance')
            ax.legend(['Trajectory-High Angle', 'Trajectory-Low Angle','Trajectory-Minimum u',"Wanted Point"])
            self.title.setText(f"Minimum u = {str(round(min_u,2))}\nHigh Angle = {str(round(high_angle,2))}\nLow Angle = {str(round(low_angle,2))}")
            self.canvas.draw()         
            del proj_high,proj_low,proj_min_u
        
        if text == "Task 4":
            self.layout_update()
            #normal proj
            proj = Projectile(self.u_slider.value(),self.g_slider.value()/10,self.angle_slider.value()/10,self.h_slider.value()/10)
            proj.populate()
            
            #r_proj
            r_angle = r_angle_solver(self.u_slider.value(),self.g_slider.value()/10,self.h_slider.value()/10)
            r_proj = Projectile(self.u_slider.value(),self.g_slider.value()/10,r_angle,self.h_slider.value()/10)
            r_proj.populate()
            
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.plot(proj.x_array,proj.y_array)
            ax.plot(r_proj.x_array,r_proj.y_array)
            ax.set_xlabel('X Distance')
            ax.set_ylabel('Y Distance')
            limiter = 1.1*max(max(max(proj.x_array),max(r_proj.x_array)),max(max(proj.y_array),max(r_proj.y_array)))
            ax.axis([0,limiter*(16/9),0,limiter])
            ax.legend(['Trajectory', 'Range'])
            range = round(r_proj.x_array[-1],2)
            self.title.setText(f"Range = {str(range)}")
            self.canvas.draw()
            del proj

        if text == "Task 5":
            self.layout_update()
            self.figure.clear()
            #r_proj
            r_angle = r_angle_solver(self.u_slider.value(),self.g_slider.value()/10,self.h_slider.value()/10)
            r_proj = Projectile(self.u_slider.value(),self.g_slider.value()/10,r_angle,self.h_slider.value()/10)
            r_proj.populate()
            range = r_proj.x_array[-1]

            #High,Low angle + minimum u
            high_angle,low_angle = angle_solver(self.u_slider.value(),self.g_slider.value()/10,self.h_slider.value()/10,int(self.Wanted_X.text()),int(self.Wanted_Y.text()))
            min_u,min_u_angle = min_u_solver(self.g_slider.value()/10,self.h_slider.value()/10,int(self.Wanted_X.text()),int(self.Wanted_Y.text())) 
            proj_min_u = Projectile(min_u,self.g_slider.value()/10,min_u_angle,self.h_slider.value()/10)
            proj_min_u.populate()   
            proj_high = Projectile(self.u_slider.value(),self.g_slider.value()/10,high_angle,self.h_slider.value()/10)
            proj_high.populate()
            proj_low = Projectile(self.u_slider.value(),self.g_slider.value()/10,low_angle,self.h_slider.value()/10)
            proj_low.populate()

            #bounding parabola
            bounding_parabola_x_array,bounding_parabola_y_array = bounding_parabola(self.u_slider.value(),self.g_slider.value()/10,self.h_slider.value()/10,range)

            ax = self.figure.add_subplot(111)
            ax.plot(r_proj.x_array,r_proj.y_array)
            ax.plot(proj_min_u.x_array,proj_min_u.y_array)
            ax.plot(proj_high.x_array,proj_high.y_array)
            ax.plot(proj_low.x_array,proj_low.y_array)
            ax.plot(bounding_parabola_x_array,bounding_parabola_y_array)
            ax.plot(int(self.Wanted_X.text()),int(self.Wanted_Y.text()),'ro',markersize = 5)
            
            ax.set_xlabel('X Distance')
            ax.set_ylabel('Y Distance')
            ax.legend(['Range', 'Minimum u','High Angle','Low Angle','Bounding Parabola',"Wanted Point"])
            limiter = 1.1*max(max(max(r_proj.x_array),max(proj_min_u.x_array)),max(max(r_proj.y_array),max(proj_min_u.y_array)))
            ax.axis([0,limiter*(16/9),0,limiter])
            self.title.setText(f"Range = {str(round(range,2))}\nMinimum u = {str(round(min_u,2))}\nHigh Angle = {str(round(high_angle,2))}\nLow Angle = {str(round(low_angle,2))}")
            self.canvas.draw()
            del r_proj,proj_min_u,proj_high,proj_low,bounding_parabola_x_array,bounding_parabola_y_array

        if text == "Task 6":
            self.layout_update()
            #normal proj
            proj = Projectile(self.u_slider.value(),self.g_slider.value()/10,self.angle_slider.value()/10,self.h_slider.value()/10)
            proj.populate()
            
            #r_proj
            r_angle = r_angle_solver(self.u_slider.value(),self.g_slider.value()/10,self.h_slider.value()/10)
            r_proj = Projectile(self.u_slider.value(),self.g_slider.value()/10,r_angle,self.h_slider.value()/10)
            r_proj.populate()
            
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.plot(proj.x_array,proj.y_array)
            ax.plot(r_proj.x_array,r_proj.y_array)
            ax.set_xlabel('X Distance')
            ax.set_ylabel('Y Distance')
            limiter = 1.1*max(max(max(proj.x_array),max(r_proj.x_array)),max(max(proj.y_array),max(r_proj.y_array)))
            ax.axis([0,limiter*(16/9),0,limiter])
            ax.legend(['Trajectory', 'Range'])
            range = round(r_proj.x_array[-1],2)
            normal_range = round(proj.x_array[-1],2)
            self.title.setText(f"Range = {str(range)}\nNormal Range = {str(normal_range)}")
            self.canvas.draw()
            del proj

        if text == "Task 7":
            self.layout_update()
            
            self.figure.clear()
            ax_x_y = self.figure.add_subplot(211)
            ax_r_t = self.figure.add_subplot(212)
            angles = [30,45,60,70.5,78,85]
            r_x_min_array = []
            r_y_min_array = []
            r_x_max_array = []
            r_y_max_array = []
            range_min_array = []
            range_max_array = []
            time_min_array = []
            time_max_array = []

            x_limit = Projectile(self.u_slider.value(),self.g_slider.value()/10,45,0).x_max
            y_limit = Projectile(self.u_slider.value(),self.g_slider.value()/10,85,0).top_y

            for angle in angles:
                proj = Projectile(self.u_slider.value(),self.g_slider.value()/10,angle,0)
                proj.populate_7(-y_limit)
                ax_x_y.plot(proj.x_array,proj.y_array)
                ax_r_t.plot(proj.t_array,proj.range_array)
                if proj.validation_r_t:    
                    x_min,y_min,range_min = get_coords(self.u_slider.value(),self.g_slider.value()/10,angle,0,proj.r_t_min)
                    x_max,y_max,range_max = get_coords(self.u_slider.value(),self.g_slider.value()/10,angle,0,proj.r_t_max)
                    range_min_array.append(range_min)
                    range_max_array.append(range_max)
                    time_min_array.append(proj.r_t_min)
                    time_max_array.append(proj.r_t_max)
                    r_x_min_array.append(x_min)
                    r_y_min_array.append(y_min)
                    r_x_max_array.append(x_max)
                    r_y_max_array.append(y_max)
                del proj

            limiter_x_y = 1.1*max(x_limit,y_limit)
            ax_x_y.axis([0,limiter_x_y*(16/9),-limiter_x_y,limiter_x_y])
            ax_x_y.set_xlabel('X Distance')
            ax_x_y.set_ylabel('Y Distance')
            ax_x_y.plot(r_x_min_array,r_y_min_array,'bo',markersize = 2.5)
            ax_x_y.plot(r_x_max_array,r_y_max_array,'ro',markersize = 2.5)
            ax_x_y.legend(["Angle = 30","Angle = 45","Angle = 60","Angle = 70.5","Angle = 78","Angle = 85","Minimum in r vs t","Maximum in r vs t"])

            ax_r_t.axis(xmin=0,ymin=0)
            ax_r_t.set_xlabel('Time')
            ax_r_t.set_ylabel('Range')
            ax_r_t.plot(time_min_array,range_min_array,'bo',markersize = 2.5)
            ax_r_t.plot(time_max_array,range_max_array,'ro',markersize = 2.5)
            ax_r_t.legend(["Angle = 30","Angle = 45","Angle = 60","Angle = 70.5","Angle = 78","Angle = 85","Minimum in r vs t","Maximum in r vs t"])
            self.canvas.draw()
        
        if text == "Task 8":
            #showing and hiding widgets
            self.layout_update()
            
            x_array,y_array,total_time = bounce_calc(self.u_slider.value(),self.g_slider.value()/10,self.angle_slider.value()/10,self.h_slider.value()/10,float(self.c_box.text()))
            
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.plot(x_array,y_array)
            ax.set_xlabel('X Distance')
            ax.set_ylabel('Y Distance')
            limiter = 1.1*max(max(x_array),max(y_array))
            ax.axis([0,limiter*(16/9),0,limiter])
            ax.legend(['Trajectory'])
            self.title.setText(f"Bounce Time = {str(round(total_time,2))}")
            self.canvas.draw()

        if text == "Task 9":
            self.layout_update()
            
            proj = Projectile(self.u_slider.value(),self.g_slider.value()/10,self.angle_slider.value()/10,self.h_slider.value()/10)
            proj.populate()

            proj_drag = Projectile(self.u_slider.value(),self.g_slider.value()/10,self.angle_slider.value()/10,self.h_slider.value()/10)
            shape =  self.shape_dropdown.currentText()
            index = self.shape_list.index(shape)
            drag_coefficient = self.drag_coefficient_list[index]
            proj_drag.populate_drag(drag_coefficient,float(self.cross_sectional_area_box.text()),float(self.Temperature_box.text()),float(self.Mass_box.text()))

            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.plot(proj.x_array,proj.y_array)
            ax.plot(proj_drag.x_array,proj_drag.y_array)
            ax.set_xlabel('X Distance')
            ax.set_ylabel('Y Distance')
            limiter = 1.1*max(max(proj.x_array),max(proj.y_array))
            ax.axis([0,limiter*(16/9),0,limiter])
            ax.legend(['Trajectory','Drag Tradjectory'])
            self.title.setText(f"Drag Coefficient = {str(drag_coefficient)}, Range = {str(round(proj_drag.x_array[-1],2))}")
            self.canvas.draw()
            del proj

    def change_slider_value(self):
        self.u_label.setText(f"u = {str(self.u_slider.value())}")
        self.g_label.setText(f"g = {str(self.g_slider.value()/10)}")
        self.angle_label.setText(f"angle = {str(self.angle_slider.value()/10)}")
        self.h_label.setText(f"h = {str(self.h_slider.value()/10)}")

    def slider_setup(self, width,range,value,step,text):
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(range[0],range[1])
        slider.setValue(value)
        slider.setSliderPosition(value)
        slider.setFixedWidth(width)
        slider.setSingleStep(step)

        slider_label = QLabel(text)

        slider_layout = QVBoxLayout()
        slider_layout.addWidget(slider)
        slider_layout.addWidget(slider_label)
        
        return slider,slider_label,slider_layout

    def layout_update(self):
        text = self.dropdown.currentText()
        self.u_label.show()
        self.u_slider.show()
        self.g_label.show()
        self.g_slider.show()
        self.h_label.hide()
        self.h_slider.hide()
        self.angle_label.hide()
        self.angle_slider.hide()
        self.Wanted_X.hide()
        self.Wanted_Y.hide()
        self.Wanted_X_label.hide()
        self.Wanted_Y_label.hide()
        self.title.hide()
        self.c_box.hide()
        self.c_label.hide()
        self.shape_dropdown.hide()
        self.cross_sectional_area.hide()
        self.cross_sectional_area_box.hide()
        self.Mass.hide()
        self.Mass_box.hide()
        self.Temperature.hide()
        self.Temperature_box.hide()


        if text == "Task 1&2":
            self.angle_label.show()
            self.angle_slider.show()
            self.h_label.show()
            self.h_slider.show()
        if text == "Task 3":
            self.angle_label.show()
            self.angle_slider.show()
            self.h_label.show()
            self.h_slider.show()
            self.Wanted_X.show()
            self.Wanted_Y.show()
            self.Wanted_X_label.show()
            self.Wanted_Y_label.show()
            self.title.show()
        if text == "Task 4":
            self.angle_label.show()
            self.angle_slider.show()
            self.h_label.show()
            self.h_slider.show()
            self.title.show()
        if text == "Task 5":
            self.h_label.show()
            self.h_slider.show()
            self.Wanted_X.show()
            self.Wanted_Y.show()
            self.Wanted_X_label.show()
            self.Wanted_Y_label.show()
            self.title.show()
        if text == "Task 6":
            self.h_label.show()
            self.h_slider.show()
            self.angle_label.show()
            self.angle_slider.show()
            self.title.show()
        if text == "Task 8":
            self.c_box.show()
            self.c_label.show()
            self.h_label.show()
            self.h_slider.show()
            self.angle_label.show()
            self.angle_slider.show()
            self.title.show()
        if text == "Task 9":
            self.h_label.show()
            self.h_slider.show()
            self.angle_label.show()
            self.angle_slider.show()
            self.shape_dropdown.show()
            self.cross_sectional_area.show()
            self.cross_sectional_area_box.show()
            self.Mass.show()
            self.Mass_box.show()
            self.Temperature.show()
            self.Temperature_box.show()

app = QApplication(sys.argv)
window = MainWindow()
window.show()
sys.exit(app.exec())