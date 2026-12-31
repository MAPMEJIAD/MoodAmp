#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 uv;
layout(location=3) in vec3 skin;
layout(location=4) in vec2 finger;
layout(location=5) in vec3 material;
uniform mat4 bone[19];
uniform mat4 camera;
uniform vec4 pluck;
uniform vec4 note;
out vec3 N;
out vec2 tex;
out vec3 albedo;
void main(){
    vec3 p=position;
    int digit=int(finger.x);
    float reach=finger.y;
    if(digit==-6){
        p.x+=.0023*note.w;
        p.z-=.002*note.w;
    }else if(digit<0 && -digit==1+int(note.y)){
        float u=clamp((p.x+.12)/.5,0.,1.);
        p.z+=.0017*note.z*sin(3.14159*u);
    }else if(digit>0){

        if(skin.y==14.){
            float pull=digit==2 ? pluck.x : (digit==3 ? pluck.y : (digit==4 ? pluck.z : 0.));
            if(digit==1) p.y+=.004*reach;
            else{
                float hook=smoothstep(.15,.95,reach);
                p+=vec3(-.007*pull,.011*reach+.009*hook+.004*pull,
                    (.022-.004*note.y)*reach+.014*pull-.008*(1.-pluck.w)*reach)*reach;
            }
        }else{
            float down=digit==2+int(note.x) ? pluck.w : 0.;
            if(digit==1) p.y+=.043*reach;
            else{
                float bend=smoothstep(.36,1.,reach);
                p.y+=bend*(.019+.009*down-.002*float(digit-2));
                p.z-=bend*(.006*float(digit-2)+.004*note.y+.004*down);
            }
        }
    }
    mat4 m=bone[int(skin.x)]*(1.-skin.z)+bone[int(skin.y)]*skin.z;
    gl_Position=camera*m*vec4(p,1.);
    N=mat3(m)*normal;
    tex=vec2(uv.x,1.-uv.y);
    albedo=material;
}
