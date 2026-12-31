#version 330 core
in vec2 tex;
in vec3 N,pos;
flat in int material;
uniform sampler2D skin;
uniform vec2 kicks;
out vec4 frag;

void main(){
    vec3 n=normalize(N);
    vec3 eye=normalize(vec3(0.,-1.,.072));
    if(dot(n,eye)<0.) n=-n;
    vec3 key=normalize(vec3(-.44,-.72,.63));
    float diffuse=max(0.,dot(n,key));
    float rim=pow(1.-max(0.,dot(n,eye)),2.);
    vec3 red=vec3(.82,.09,.13);
    vec3 color;
    if(material==0){
        vec3 base=texture(skin,tex).rgb;
        float falloff=smoothstep(.70,1.52,pos.z);
        color=base*(.56+.58*diffuse)*vec3(1.,.92,.98);
        color+=red*(.28*max(n.x,0.)+.59*rim+.045);
        color*=.12+.88*falloff;
    }else{
        vec3 reflected=reflect(-eye,n);
        float strip=pow(max(0.,dot(reflected,normalize(vec3(.45,-.3,.75)))),9.);
        float band=pow(abs(reflected.x),8.);
        float gloss=.15+diffuse*.39+.46*rim+.28*band+.82*strip;
        if(material==1) color=vec3(.06,.035,.05);
        else if(material==2) color=vec3(.19,.035,.055)*(.56+gloss)+red*(.45*band+.55*strip);
        else if(material==3) color=vec3(.78,.70,.73)*gloss+red*(.27*rim+.18*band);
        else if(material==4){
            vec2 hub=pos.x<0.?vec2(-1.06,.46):pos.z>1.5?vec2(1.13,.45):vec2(.904,1.01);
            vec2 radial=pos.xy-hub;
            float lathe=.56+.36*pow(abs(cos(atan(radial.y,radial.x)*2.+reflected.y*3.)),4.);
            lathe+=.07*cos(length(radial)*170.);
            color=vec3(.95,.60,.34)*(.34+.68*gloss)+red*.17;
            color*=pos.z>1.25?lathe: .80;
        }
        else if(material==5) color=vec3(.094,.067,.11)*(.8+.55*gloss);
        else color=vec3(1.,.79,.61)*(.72+.38*diffuse);
        // Brief reflected light on each struck resonant head and inlay.
        if(pos.y<-.035 && pos.z<.91 && abs(pos.x)<.92){
            float hit=pos.x<0.?kicks.x:kicks.y;
            float radius=length(vec2(abs(pos.x)-.46,pos.z-.466));
            color+=hit*vec3(.86,.17,.12)*(.24+.68*exp(-abs(radius-.37)*23.));
        }
    }
    frag=vec4(color,1.);
}
