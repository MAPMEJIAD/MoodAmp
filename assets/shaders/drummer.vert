#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
layout(location=3) in vec3 joints;
layout(location=4) in float kind;
uniform mat4 bone[27];
uniform vec4 expression; // eyelids, right and left grip pressure, idle breeze
uniform vec3 gripPoint[2], shaft[2];
uniform float buttToGrip, stickReach;
out vec2 tex;
out vec3 N, pos;
flat out int material;

// Project loose hair out of a moving capsule. The root stays on the scalp.
vec3 outside(vec3 point, vec3 a, vec3 b, float radius){
    vec3 axis=b-a;
    vec3 delta=point-a-axis*clamp(dot(point-a,axis)/max(dot(axis,axis),.00001),0.,1.);
    float d=max(.0001,length(delta));
    return point+delta*max(0.,radius/d-1.);
}

void main(){
    mat4 transform=bone[int(joints.x)]*(1.-joints.z)+bone[int(joints.y)]*joints.z;
    // The shafts pivot in the fingers, independently of wrist flexion.
    if(kind==6.) transform=bone[int(joints.x)==6 ? 21:22];
    vec3 local=position;
    if(kind==0.){
        int a=int(joints.x), b=int(joints.y);
        float w=joints.z;
        if(a==20){
            // Waist to lumbar spine to chest. Leave the seated hips planted.
            mat4 back=w*bone[25]+(1.-w)*bone[20];
            float chest=smoothstep(.88,1.22,position.z);
            transform=back*(1.-chest)+bone[1]*chest;
        }else if(a==1 && (b==4 || b==7)){
            int collar=b==4?23:24;
            float shoulder=smoothstep(.18,.30,abs(position.x));
            transform=bone[1]*(1.-shoulder)+bone[collar]*(shoulder-w)+bone[b]*w;
        }else if(a==1 && b==2){
            mat4 neck=bone[1]*(1.-w)+bone[26]*w;
            float head=smoothstep(1.51,1.61,position.z);
            transform=neck*(1.-head)+bone[2]*head;
            // Each eye has a different centre in the posed source mesh.
            float dx=position.x-(position.x<0.?-.065:.086);
            float dz=position.z-1.759;
            float lid=(1.-smoothstep(.032,.049,abs(dx)))*
                      (1.-smoothstep(.024,.043,abs(dz)))*
                      (1.-smoothstep(1.35,1.39,position.y));
            local.z-=expression.x*lid*(dz+.005);
        }else if(a==2){
            // Keep the roots with the scalp and limit the travel of loose
            // strands near the cheek, collar and lifted sticks.
            float loose=smoothstep(.175,.275,length(position-vec3(.01,1.47,1.79)));
            float tip=smoothstep(1.62,1.76,position.z);
            float rear=smoothstep(1.48,1.65,position.y);
            float strand=sin(position.x*48.+position.y*36.);
            w=mix(w,sqrt(w),loose)*tip*(.88+.12*strand)*(.68+.32*max(rear,loose));
            transform=bone[2]*(1.-w)+bone[b]*w;
            local.x+=w*expression.w*strand;
        }else if(b==6 || b==9){
            int hand=b==6?0:1;
            vec3 q=position-gripPoint[hand];
            float u=dot(shaft[hand],q);
            vec3 radial=q-u*shaft[hand];
            float curl=smoothstep(.012,.026,length(radial))*
                        (1.-smoothstep(.046,.089,length(radial)))*
                        (1.-smoothstep(.035,.087,abs(u)));
            local+=radial*curl*w*expression[hand+1];
        }
    }
    vec3 p=(transform*vec4(local,1.)).xyz;
    if(kind==0. && joints.x==2.){
        vec3 root=(bone[2]*vec4(position,1.)).xyz;
        vec3 scalp=(bone[2]*vec4(.01,1.47,1.79,1.)).xyz;
        vec3 tip=p;
        for(int i=0;i<2;++i){
            int upper=4+3*i;
            vec3 shoulder=(bone[upper]*vec4(i==0?-.219:.219,1.52,1.383,1.)).xyz;
            vec3 elbow=(bone[upper]*vec4(i==0?vec3(-.463,1.439,1.164):vec3(.445,1.445,1.144),1.)).xyz;
            vec3 grip=(bone[21+i]*vec4(gripPoint[i],1.)).xyz;
            vec3 dir=mat3(bone[21+i])*shaft[i];
            tip=outside(tip,shoulder,elbow,.115);
            tip=outside(tip,elbow,grip,.096);
            tip=outside(tip,grip-buttToGrip*dir,grip+stickReach*dir,.027);
        }
        vec3 collar=(bone[1]*vec4(0.,1.5,1.39,1.)).xyz;
        tip=outside(tip,collar,collar,.19);
        p=mix(p,tip,smoothstep(0.,.32,joints.z));
        p=outside(p,scalp,scalp,min(.211,length(root-scalp)));
    }
    // Blend the seat setback out towards the ankles, keeping the boots on the pedals.
    if(kind==0. && joints.x==20.)
        p.y-=bone[20][3].y*(1.-smoothstep(.20,.75,position.z));
    // Toe flex follows each bass pedal while the thighs stay planted.
    if(kind==0. && p.z<.4){
        int pedal=p.x<0.?16:19;
        p=mix(p,(bone[pedal]*vec4(p,1.)).xyz,1.-smoothstep(.07,.38,p.z));
    }
    pos=p;
    N=mat3(transform)*normal;
    tex=uv;
    material=int(kind);
    // Match the source Blender orthographic camera, looking slightly down.
    gl_Position=vec4(p.x/1.96, ((p.z-1.105)*.9974+(p.y-.86)*.072)/1.48,
                     (p.y-.072*p.z)*.35,1.);
}
