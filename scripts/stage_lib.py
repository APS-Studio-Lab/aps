import bpy,math,random,os
OUT=os.path.abspath('.')
from mathutils import Vector
def hexc(h,a=1):
    h=h.lstrip('#');c=[int(h[i:i+2],16)/255 for i in(0,2,4)];return tuple((x/12.92 if x<=.04045 else((x+.055)/1.055)**2.4) for x in c)+(a,)
PA,DG,LG,MI,GO,INK,RED='#F7F0DF','#17402F','#1E7A58','#BFE0D0','#F2B211','#1B1B26','#D9482F'
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.preferences.addon_enable(module='cycles')
    s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=28;s.cycles.use_denoising=True;s.cycles.max_bounces=4
    s.render.resolution_x,s.render.resolution_y=810,1440;s.view_settings.view_transform='Standard';s.render.threads_mode='AUTO'
    w=bpy.data.worlds.new('w');s.world=w;w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(1,.97,.9,1);w.node_tree.nodes['Background'].inputs[1].default_value=.35;return s
def mat(n,col,rough=.6,metal=0,coat=0,bump=0,scale=60,sss=0):
    m=bpy.data.materials.new(n);m.use_nodes=True;t=m.node_tree;b=t.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=hexc(col);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;b.inputs['Coat Weight'].default_value=coat
    if sss:b.inputs['Subsurface Weight'].default_value=sss;b.inputs['Subsurface Scale'].default_value=.08
    if bump:
        n1=t.nodes.new('ShaderNodeTexNoise');n1.inputs['Scale'].default_value=scale;n1.inputs['Detail'].default_value=8;b1=t.nodes.new('ShaderNodeBump');b1.inputs['Strength'].default_value=bump;b1.inputs['Distance'].default_value=.02;t.links.new(n1.outputs[0],b1.inputs['Height']);t.links.new(b1.outputs[0],b.inputs['Normal'])
    return m
def obj(name,v,f,m,smooth=True):
    me=bpy.data.meshes.new(name);me.from_pydata(v,[],f);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);me.materials.append(m)
    if smooth:
        for p in me.polygons:p.use_smooth=True
    return o
def lathe(prof,m,n=128,name='l',mod=None):
    v=[];f=[];k=len(prof)
    for i in range(n):
        a=i/n*2*math.pi
        for j,(r,z) in enumerate(prof):
            if mod:r,z=mod(a,j,r,z)
            v.append((r*math.cos(a),r*math.sin(a),z))
    for i in range(n):
        for j in range(k-1):
            a=i*k+j;b=((i+1)%n)*k+j;f.append((a,b,b+1,a+1))
    return obj(name,v,f,m)
def parent(os,loc=(0,0,0),rot=(0,0,0),s=1):
    e=bpy.data.objects.new('e',None);bpy.context.collection.objects.link(e)
    for o in os:
        if o.parent is None:o.parent=e
    e.location=loc;e.rotation_euler=rot;e.scale=(s,s,s);return e
def sponge(R,z0,h,m):
    r=.05;p=[(0,z0),(R-r,z0),(R,z0+r)]+[(R,z0+h*.5)]+[(R,z0+h)];p+=[(0,z0+h)];return lathe(p,m,160)
def icing(R,ztop,m,seed=1,depth=.45,th=.055):
    rnd=random.Random(seed);n=240;N=rnd.choice([11,12,13]);L=[rnd.uniform(.35,1) for _ in range(N)]
    def dr(a):
        x=a/(2*math.pi)*N;i=int(x)%N;u=x-int(x);w=math.sin(math.pi*u)**.55;return depth*(.16+.84*L[i]*w)
    K=14;v=[];f=[]
    for i in range(n):
        a=i/n*2*math.pi;d=dr(a);pr=[(0,ztop+th),(R*.5,ztop+th),(R-.03,ztop+th),(R+th*.55,ztop+th*.75),(R+th,ztop)]
        for q in range(1,6):pr.append((R+th*(1+.25*math.sin(q/5*2.2)),ztop-d*q/5))
        pr+=[(R+th*.75,ztop-d-th*.75),(R+th*.2,ztop-d-th*.9),(R-.01,ztop-d-th*.4),(R-.02,ztop-d*.3)]
        k=len(pr)
        for r,z in pr:v.append((r*math.cos(a),r*math.sin(a),z))
    for i in range(n):
        for j in range(k-1):
            a=i*k+j;b=((i+1)%n)*k+j;f.append((a,b,b+1,a+1))
    o=obj('ic',v,f,m);s=o.modifiers.new('s','SUBSURF');s.levels=s.render_levels=1;return o
def sphere(r,loc,m):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24,radius=r,location=loc);o=bpy.context.object;o.data.materials.append(m);bpy.ops.object.shade_smooth();return o
def tube(pts,r,m,cyc=False):
    c=bpy.data.curves.new('c','CURVE');c.dimensions='3D';c.bevel_depth=r;c.bevel_resolution=6;s=c.splines.new('NURBS');s.points.add(len(pts)-1)
    for p,q in zip(s.points,pts):p.co=(*q,1)
    s.use_endpoint_u=not cyc;s.use_cyclic_u=cyc;s.order_u=3;c.resolution_u=16;o=bpy.data.objects.new('t',c);bpy.context.collection.objects.link(o);c.materials.append(m);return o
def plate(R,m,z=0):return lathe([(0,z+.02),(R*.62,z+.02),(R*.72,z+.045),(R*.97,z+.12),(R,z+.125),(R,z+.1),(R*.72,z),(0,z)],m,160)
def cherry(z,m,stem,s=1):return[sphere(.15*s,(0,0,z+.1*s),m),tube([(0,0,z+.22*s),(.02*s,0,z+.38*s),(.12*s,0,z+.55*s)],.014*s,stem)]
def box(d,loc,m,bev=.03):
    bpy.ops.mesh.primitive_cube_add(size=1,location=loc);o=bpy.context.object;o.scale=d;bpy.ops.object.transform_apply(location=False,scale=True,rotation=False);b=o.modifiers.new('b','BEVEL');b.width=bev;b.segments=4;o.data.materials.append(m);return o
def fork(m,L=3.0):
    # tines point to -Z origin at tip, handle +Z
    out=[(-.20,0),(-.215,.62),(-.15,.86),(-.055,.98),(-.05,1.5),(-.085,L-.1),(-.05,L),(.05,L),(.085,L-.1),(.05,1.5),(.055,.98),(.15,.86),(.215,.62),(.20,0),(.15,0),(.135,.52),(.085,.52),(.08,0),(.03,0),(.022,.52),(-.022,.52),(-.03,0),(-.08,0),(-.085,.52),(-.135,.52),(-.15,0)]
    c=bpy.data.curves.new('f','CURVE');c.dimensions='2D';c.fill_mode='BOTH';c.extrude=.012;c.bevel_depth=.014;c.bevel_resolution=3;s=c.splines.new('POLY');s.points.add(len(out)-1)
    for p,(x,y) in zip(s.points,out):p.co=(x,y,0,1)
    s.use_cyclic_u=True;o=bpy.data.objects.new('f',c);bpy.context.collection.objects.link(o);bpy.context.view_layer.objects.active=o;o.select_set(True);bpy.ops.object.convert(target='MESH');o=bpy.context.object
    rm=o.modifiers.new('r','REMESH');rm.mode='VOXEL';rm.voxel_size=.011;bpy.ops.object.modifier_apply(modifier='r')
    for v in o.data.vertices:
        x,y,z=v.co;b=.20*math.exp(-((y-.55)/.42)**2)-.10*math.exp(-((y-1.3)/.5)**2)+.10*math.exp(-((y-L*.8)/.8)**2);v.co=(x,z+b-.03,y)
    sm=o.modifiers.new('sm','SMOOTH');sm.iterations=4;sm.factor=.5
    for p in o.data.polygons:p.use_smooth=True
    o.data.materials.clear();o.data.materials.append(m);o.select_set(False);return o
def aim(o,tip,frm):
    # fork tip at 'tip', handle going toward frm
    d=(Vector(frm)-Vector(tip)).normalized();o.rotation_mode='QUATERNION';o.rotation_quaternion=d.to_track_quat('Z','Y');o.location=tip
def tyre(R,mr,mw,mh):
    W=R*.36;os=[];pr=[]
    for i in range(25):
        a=-math.pi*.62+i/24*math.pi*1.24;x=R*.80+R*.20*math.cos(a)**1 if abs(a)<math.pi/2 else R*.80+R*.2*math.cos(a);z=W*.62*math.sin(a) if abs(a)<1.57 else W*.62*math.sin(a);pr.append((x,z))
    pr=[(R*.60,-W*.50)]+[(R*.78,-W*.62),(R*.93,-W*.56),(R*.985,-W*.40),(R,-W*.2),(R,W*.2),(R*.985,W*.40),(R*.93,W*.56),(R*.78,W*.62)]+[(R*.60,W*.50)];o=lathe(pr,mr,128);o.modifiers.new('s','SUBSURF').render_levels=2;os.append(o)
    n=44
    for i in range(n):
        a=i/n*2*math.pi
        for sgn in(-1,1):
            b=box((R*.07,R*.085,W*.40),(0,0,0),mr,.008);b.rotation_mode='XYZ';b.location=((R*1.0)*math.cos(a+sgn*.035),(R*1.0)*math.sin(a+sgn*.035),sgn*W*.26);b.rotation_euler=(sgn*.35,0,a);os.append(b)
    for z in(W*.63,-W*.63):
        bpy.ops.mesh.primitive_torus_add(major_radius=R*.84,minor_radius=R*.012,location=(0,0,z*.985),major_segments=96);t=bpy.context.object;t.data.materials.append(mr);os.append(t)
    os.append(lathe([(R*.60,-W*.5),(R*.62,-W*.44),(R*.56,-W*.30),(R*.56,W*.30),(R*.62,W*.44),(R*.60,W*.5)],mw,128))
    for i in range(5):
        b=box((R*.50,R*.15,W*.16),(R*.31*math.cos(i/5*6.283),R*.31*math.sin(i/5*6.283),W*.22),mw,.03);b.rotation_euler=(0,0,i/5*6.283);os.append(b)
    os.append(lathe([(0,W*.36),(R*.13,W*.36),(R*.15,W*.30),(R*.15,0),(0,0)],mh,64));return os
def stage(floor,wall,rough=.85,bump=.15):
    m=mat('st',wall,rough,bump=bump,scale=220);n=24;pr=[(-7,0)]+[(3.0+2*math.sin(i/n*1.5708),2-2*math.cos(i/n*1.5708)) for i in range(n+1)]+[(5,14)]
    v=[];f=[]
    for x in(-14,14):
        for y,z in pr:v.append((x,y,z))
    k=len(pr)
    for j in range(k-1):f.append((j,k+j,k+j+1,j+1))
    o=obj('stage',v,f,m);o['stage']=1;return o
def sun(rot,e=4,size=.03,col=(1,.93,.80)):
    l=bpy.data.lights.new('s','SUN');l.energy=e;l.angle=size;l.color=col;o=bpy.data.objects.new('s',l);bpy.context.collection.objects.link(o);o.rotation_euler=rot;return o
def area(loc,tgt,e,size=4,col=(1,1,1)):
    l=bpy.data.lights.new('a','AREA');l.energy=e;l.size=size;l.color=col;o=bpy.data.objects.new('a',l);bpy.context.collection.objects.link(o);o.location=loc;o.rotation_mode='QUATERNION';o.rotation_quaternion=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y');return o
def window(center,sunrot,w=2.6,h=4.2,nx=3,ny=5,bar=.10):
    # gobo: wall with a paned opening, perpendicular to the sun
    from mathutils import Euler
    q=Euler(sunrot).to_quaternion();mk=mat('gobo','#000000',1);os=[]
    def q2(x,y,sx,sy):
        b=box((sx,sy,.02),(0,0,0),mk,.001);b.rotation_mode='QUATERNION';b.rotation_quaternion=q;b.location=Vector(center)+q@Vector((x,y,0));b.visible_camera=False;b.visible_glossy=False;b.visible_diffuse=False;b['stage']=1
    B=30
    q2(-w/2-B/2,0,B,2*B);q2(w/2+B/2,0,B,2*B);q2(0,h/2+B/2,w,B);q2(0,-h/2-B/2,w,B)
    for i in range(1,nx):q2(-w/2+i*w/nx,0,bar,h)
    for i in range(1,ny):q2(0,-h/2+i*h/ny,w,bar)
def cam(loc,tgt,lens=50,fst=None,foc=None):
    c=bpy.data.cameras.new('c');c.lens=lens;c.sensor_fit='VERTICAL';c.sensor_height=36;o=bpy.data.objects.new('c',c);bpy.context.collection.objects.link(o);o.location=loc;o.rotation_mode='QUATERNION';o.rotation_quaternion=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y');bpy.context.scene.camera=o
    if fst:c.dof.use_dof=True;c.dof.aperture_fstop=fst;c.dof.focus_distance=(Vector(foc)-Vector(loc)).length
def shoot(name):
    s=bpy.context.scene;s.render.filepath=f'{OUT}/{name}.png';bpy.ops.render.render(write_still=True)
    for o in bpy.data.objects:
        if o.get('stage'):o.hide_render=True
    s.render.film_transparent=True;s.render.image_settings.color_mode='RGBA';s.cycles.samples=8;s.render.filepath=f'{OUT}/{name}_m.png';bpy.ops.render.render(write_still=True);s.render.image_settings.color_mode='RGB'
