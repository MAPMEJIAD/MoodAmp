#version 330 core
in vec3 N;
in vec2 tex;
in vec3 albedo;
uniform sampler2D diffuse;
out vec4 frag;
void main(){
    vec3 n=normalize(N);
    vec3 key=normalize(vec3(.4,-1.,.8));
    float light=max(0.,dot(n,key));
    float edge=pow(1.-abs(n.y),3.);
    vec3 c;
    if(albedo.r<0.){
        c=texture(diffuse,tex).rgb*(.84+.21*light);
    }else{
        float spec=pow(max(0.,dot(n,normalize(vec3(.3,-1.,.38)))),28.);
        c=pow(albedo,vec3(.47))*(.46+.76*light)+vec3(.26,.21,.23)*spec;
    }
    c+=vec3(.22,.017,.041)*edge;
    frag=vec4(c,1.);
}