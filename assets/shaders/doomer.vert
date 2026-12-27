#version 330 core
layout(location=0) in vec3 point;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 texcoord;
layout(location=3) in vec4 ids;
layout(location=4) in vec4 weights;
uniform mat4 joint[60];
uniform mat4 camera;
uniform int kind;
uniform vec4 expression;
uniform vec3 plume[9];
out vec3 N, P;
out vec2 uv;
void main(){
    if(kind==10 || kind==11){
        uv=texcoord;
        P=vec3(0.);
        N=vec3(0.,0.,1.);
        vec3 right=normalize(vec3(camera[0].x,camera[1].x,camera[2].x));
        vec3 up=normalize(vec3(camera[0].y,camera[1].y,camera[2].y));
        vec3 front=cross(right,up);
        vec3 p;
        if(kind==10){
            p=plume[0]+front*.0048+(uv.x*right+(2.*uv.y-1.)*up)*.022;
        }else{
            float h=uv.y;
            float time=expression.x;
            float f=h*8.;
            int i=min(7,int(f));
            vec3 source=mix(plume[i],plume[i+1],f-float(i));
            float drift=h*(-.086-.036*h+.029*sin(h*10.-time*2.7)+.018*sin(h*17.-time*4.1));
            p=source+vec3(0.,0.,.315*h)+front*.005+right*(drift+uv.x*(.017+.084*h));
        }
        gl_Position=camera*vec4(p,1.);
        return;
    }
    mat4 skin=joint[int(ids.x)]*weights.x+joint[int(ids.y)]*weights.y
              +joint[int(ids.z)]*weights.z+joint[int(ids.w)]*weights.w;
    N=mat3(skin)*normal;
    uv=texcoord;
    P=point;
    gl_Position=camera*skin*vec4(point,1.);
}
